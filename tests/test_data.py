import unittest
import pandas as pd
from energy.diary import clean, QUESTIONS


def record(day, t="18:00:00", end=None, pid='one', **answers):
    return dict(pid=pid, start=f'{day} {t}', end=end or f'{day} {t}',
                **{q: answers.get(q, 3) for q in QUESTIONS})


class CalendarTest(unittest.TestCase):
    def test_only_same_day_completions_started_in_window(self):
        d = pd.DataFrame([
            record('2021-11-01', '16:59:59'), record('2021-11-02', '17:00:00'),
            record('2021-11-03', '22:59:59'), record('2021-11-04', '23:00:00'),
            record('2021-11-05', '18:00:00', '2021-11-06 00:00:01'),
            record('2021-11-06', '21:00:00', '2021-11-06 18:00:01'),
            record('2021-11-07', q4=6)])
        main, _ = clean(d)
        late, _ = clean(d, until=24)
        self.assertEqual(main.day.dt.day.tolist(), [2, 3])
        self.assertEqual(late.day.dt.day.tolist(), [2, 3, 4])

    def test_duplicate_equality_includes_unused_answers_and_missingness(self):
        d = pd.DataFrame([
            record('2021-11-01', '19:00:00', q6_5=None),
            record('2021-11-01', '18:00:00', q6_5=None),
            record('2021-11-02', q8=1), record('2021-11-02', q8=2),
            record('2021-11-03', q6_6=None), record('2021-11-03'),
            record('2021-11-03', pid='two')])
        main, stats = clean(d)
        strict, _ = clean(d, drop_all=True)
        self.assertEqual(main.pid.tolist(), ['one', 'two'])
        self.assertEqual(main.start.dt.hour.tolist(), [19, 18])
        self.assertEqual(strict.pid.tolist(), ['two'])
        self.assertEqual(stats['conflict_days'], 2)

    def test_only_adjacent_days_within_one_student_are_paired(self):
        from energy.diary import pairs
        d, _ = clean(pd.DataFrame([
            record('2021-12-31', q4=5),
            record('2022-01-01', q4=2, q6_6=None),
            record('2022-01-02', q4=3),
            record('2022-01-04', q4=1),
            record('2022-01-03', pid='two', q4=4)]))
        out = pairs(d)
        self.assertEqual(out.target.tolist(), [2, 3])
        self.assertEqual(out.low.tolist(), [1, 0])
        self.assertEqual(out.q4.tolist(), [5, 2])
        self.assertEqual(out.day.dt.day.tolist(), [1, 2])
        self.assertEqual(out['F6'].tolist(), [True, False])

    def test_dev_loader_returns_development_surveys_and_auditable_clock(self):
        from energy.source import RAW
        if not RAW.is_dir():
            self.skipTest('requires downloaded development files')
        from energy.diary import development
        d = development()
        self.assertEqual(d.pid.nunique(), 132)
        self.assertEqual(set(d.columns), {'pid', 'start', 'end', *QUESTIONS})
        self.assertTrue(d.pid.str.fullmatch(r'D\d{3}').all())
