import unittest
import pandas as pd
from tests.test_data import record
from energy.audit import changes
from energy.diary import pairs, clean


class CleaningComparison(unittest.TestCase):
    def test_added_late_record_can_invalidate_an_earlier_record(self):
        frame = pd.DataFrame([record('2022-01-01'), record('2022-01-02'),
                              record('2022-01-02','23:01:00', q4=1),
                              record('2022-01-03','23:03:00', q4=1),
                              record('2022-01-04')])
        before = pairs(clean(frame,23)[0])
        after = pairs(clean(frame,24)[0])
        diff = changes(before, after)
        self.assertEqual((diff['added'],diff['removed'],diff['net']), (1,1,0))

    def test_whole_audit_describes_development_only(self):
        from energy.source import RAW
        if not RAW.exists():
            self.skipTest('requires downloaded development files')
        from energy.audit import audit
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            out = Path(folder)
            audit(out/'audit',out/'private',out/'processed')
            tab = pd.read_csv(out/'audit'/'cleaning.csv').set_index('policy')
            self.assertEqual(tab.loc['main','f6_people'], 132)
            self.assertEqual(tab.loc['main','f6_pairs'],13857)
            self.assertEqual(tab.loc['main','f6_low'],4196)
            self.assertEqual(len(tab),4)
            self.assertEqual(tab.loc['late','net'],193)
