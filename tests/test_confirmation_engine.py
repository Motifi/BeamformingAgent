"""Synthetic confirmation-state regressions; no registered raw panel is opened."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from d2d_opt import confirmation as c


class ConfirmationTests(unittest.TestCase):
    def test_map_families_follow_registry_instead_of_id_ranges(self):
        rows=[dict(map=i,family=('B' if i%2 else 'A')) for i in range(12)]
        s=c.strata_from_registration(rows,{str(i) for i in range(12)})
        self.assertEqual(s['10'],'A');self.assertEqual(s['3'],'B')
        rows[0]['family']='B'
        with self.assertRaises(ValueError):c.strata_from_registration(rows,set(s))

    def test_exclusive_file_cannot_replace_prior_contents(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'sentinel'
            c.exclusive_bytes(path,b'one')
            with self.assertRaises(FileExistsError):c.exclusive_bytes(path,b'two')
            self.assertEqual(path.read_bytes(),b'one')

    def test_incomplete_gate_does_not_create_lock(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(c,'FORMAL',Path(temp)):
            with patch.object(c,'dev_document',return_value={'passed_development_gate':False}):
                with self.assertRaises(ValueError):c.create_lock({},'unreviewed')
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_resume_commits_each_route_once_and_scores_only_complete_panel(self):
        rows=[dict(map=i,route=0,family=('A' if i%2 else 'B')) for i in range(12)]
        spec={'method':{'k':8},'control':{'solver':'protected'}}
        class ToyPolicy:
            def __call__(self,x,w,n):
                beam=np.zeros((len(x),8,4),complex);beam[...,0]=np.sqrt(c.TX_POWER)
                return beam
        def route(row,cohort):
            h=np.zeros((144,8,8,4),complex);h[:,np.arange(8),np.arange(8),0]=1
            return c.Route(row['map'],0,h,np.ones(8),1e-4,np.arange(25,144))
        with tempfile.TemporaryDirectory() as temp,patch.object(c,'FORMAL',Path(temp)),patch.object(c,'manifest',return_value={}),\
          patch.object(c,'panel',return_value=SimpleNamespace(scored_frames=1428)),patch.object(c,'formal_route',side_effect=route):
            registered_read=c.read
            def read(path):return {'holdout':rows} if path.name=='splits.json' else registered_read(path)
            with patch.object(c,'read',side_effect=read):
                lock=c.FORMAL/'lock.json'
                c.exclusive_bytes(lock,c.serialized(dict(spec=spec,inputs={},passed_development_gate=True,development_replays={})))
                digest=c.file_digest(lock)
                with self.assertRaises(ValueError):c.execute('wrong')
                with patch.object(c,'policy',side_effect=[ToyPolicy(),RuntimeError('interruption')]):
                    with self.assertRaisesRegex(RuntimeError,'interruption'):c.execute(digest)
                control=list((c.FORMAL/'routes'/'control').glob('*.npz'))
                self.assertEqual(len(control),12)
                self.assertFalse((c.FORMAL/'result.json').exists())
                before=[(p.stat().st_mtime_ns,c.file_digest(p)) for p in control]
                with patch.object(c,'policy',return_value=ToyPolicy()) as policy:
                    c.execute(digest);self.assertEqual(policy.call_count,3)
                    c.execute(digest);self.assertEqual(policy.call_count,3)
                self.assertEqual(before,[(p.stat().st_mtime_ns,c.file_digest(p)) for p in control])
                result=json.loads((c.FORMAL/'result.json').read_bytes())
                self.assertEqual(result['frames'],1428)
                self.assertEqual(result['strata']['3'],'A')
                self.assertEqual(result['paired']['ci95'],[0.,0.])
                self.assertFalse(result['achieved'])
