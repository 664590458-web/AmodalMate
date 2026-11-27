"""The unpublished, single-case namespace cannot be used for another case or plan."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime/core'))
from pipeline_core import trial_release as trial
from pipeline_core.storage import digest, object_hash, save


class TrialScopeTests(unittest.TestCase):
    def test_scope_and_failure_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trial,'CHECKOUT',Path(tmp)), patch.object(trial,'NATIVE',Path(tmp)/'native'):
            run=trial.NATIVE/'runs/case'; batch=trial.NATIVE/'batches/test'
            save(batch/'plan.json',dict(cases=[dict(run_name='case',source_split='train')]))
            save(run/'inputs.json',{}); save(run/'spec.json',dict(resource_limits={'model_requests':1},evaluation_memory_v1={'manifest_sha256':'fixture'}))
            scope=dict(run=str(run),batch=str(batch),plan_sha256=digest(batch/'plan.json'),inputs_sha256=digest(run/'inputs.json'),limits={'model_requests':1},memory_manifest='fixture')
            pending=trial.store()/'pending';save(pending/'pipeline_core/__main__.py',{})
            files={'pipeline_core/__main__.py':digest(pending/'pipeline_core/__main__.py')}; evidence={}
            for name in trial.EVIDENCE:
                p=pending/'evidence'/(name+'.json');save(p,dict(passed=True,plan_sha256=scope['plan_sha256'],core_digest=object_hash(files)));evidence[name]=digest(p)
            record=dict(version=trial.VERSION,publishable=False,scope=scope,files=files,evidence=evidence)
            save(pending/'manifest.json',record);dest=pending.with_name(object_hash(record));pending.rename(dest)
            self.assertEqual(trial.verify(dest,run),record)
            with self.assertRaisesRegex(ValueError,'different run'):trial.verify(dest,run.with_name('other'))
            save(dest/'evidence/reader_tests.json',{'passed':False})
            with self.assertRaisesRegex(ValueError,'evidence changed'):trial.verify(dest,run)
            save(batch/'plan.json',{})
            with self.assertRaisesRegex(ValueError,'plan changed'):trial.verify(dest,run)
