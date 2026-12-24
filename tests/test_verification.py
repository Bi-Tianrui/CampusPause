from datetime import date
import unittest
import numpy as np
import pandas as pd


class VerificationTest(unittest.TestCase):
    def test_reference_dates_reject_disagreement_and_keep_distinct_questions(self):
        from energy.verify import reference_days
        def r(day,hour,q7='5'):
            times=[f'2022-02-0{day} {hour}:00:00',f'2022-02-0{day} {hour}:01:00']
            return ['a','x',*times,'4','1','3','5','2','','6','4',q7,'1','2']
        data = [r(1,17),r(1,20),r(2,19),r(2,20,'4'),r(3,23)]
        main=reference_days(data,23,False)
        self.assertEqual(main,{date(2022,2,1):(3,4,6,1,5,None)})
        self.assertEqual(list(reference_days(data,24,True)),[date(2022,2,3)])

    def test_builds_plain_python_history_without_dropping_gaps(self):
        from energy.verify import window
        d = {date(2022,3,day): (v,5,1,4,3,2) for day,v in [(1,4),(2,2),(8,3),(9,1),(10,1)]}
        values=window(d,date(2022,3,10))
        self.assertEqual(values['q4_n'],2)
        self.assertEqual(values['q4_mean'],2.5)
        self.assertEqual(values['q4_delta'],-1.5)
        self.assertEqual(values['smooth_n'],2)
        self.assertEqual(values['smooth_k'],1)

    def test_realized_role_overlap_is_detected(self):
        from energy.verify import check_roles
        from energy.design import schedule
        x = pd.DataFrame(dict(pid=np.repeat(np.arange(60),5)))
        split=schedule(x)[0]
        check_roles(x,split)
        split.inner[0].stop[0]=split.inner[0].fit[0]
        with self.assertRaises(ValueError):
            check_roles(x,split)

    def test_saved_probabilities_must_reproduce_person_and_day_scores(self):
        from energy.verify import validate_score
        frame=pd.DataFrame(dict(pid=['a','a','b'],low=[1,0,1],p=[1.,0.,.4]))
        summary=dict(people=2,pairs=3,low=2,brier=.18,brier_day=.12)
        validate_score(frame,'p',summary)
        frame.loc[0,'p']=.9
        with self.assertRaises(ValueError):
            validate_score(frame,'p',summary)
