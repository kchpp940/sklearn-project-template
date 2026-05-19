#!/usr/bin/env python
import os
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timedelta

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import RunCleaner


class TestRunCleaner(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.saved_dir = Path(self.test_dir) / "saved"
        self.archive_dir = Path(self.test_dir) / "archive"
        self.saved_dir.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def _get_recent_run_id(self):
        now = datetime.now()
        return now.strftime('%m%d_%H%M%S')

    def _get_old_run_id(self):
        old = datetime.now() - timedelta(days=60)
        return old.strftime('%m%d_%H%M%S')

    def _create_run_dir(self, exper_name, run_id, has_model=True, has_summary=True, add_error_log=False):
        run_dir = self.saved_dir / exper_name / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        config = {"name": exper_name, "model": {"type": "TestModel"}}
        with open(run_dir / "config.json", "w") as f:
            json.dump(config, f)

        if has_model:
            with open(run_dir / "model.pkl", "wb") as f:
                f.write(b"fake model data")

        if has_summary:
            summary = {
                "experiment_name": exper_name,
                "run_id": run_id,
                "status": "success"
            }
            with open(run_dir / "run_summary.json", "w") as f:
                json.dump(summary, f)

        with open(run_dir / "report_train.txt", "w") as f:
            f.write("fake report content")

        if add_error_log:
            with open(run_dir / "error.log", "w") as f:
                f.write("Some error occurred")

        return run_dir

    def test_scan_empty_dir(self):
        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir))
        report = cleaner.scan_and_report()
        self.assertEqual(report["total_runs"], 0)

    def test_detect_incomplete_missing_model(self):
        run_id = self._get_recent_run_id()
        self._create_run_dir("TestExperiment", run_id, has_model=False)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir))
        report = cleaner.scan_and_report()

        self.assertEqual(len(report["to_delete"]), 1)
        self.assertEqual(report["to_delete"][0]["category"], "incomplete")
        self.assertIn("model.pkl", report["to_delete"][0]["reason"])

    def test_detect_incomplete_missing_summary(self):
        run_id = self._get_recent_run_id()
        self._create_run_dir("TestExperiment", run_id, has_summary=False)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir))
        report = cleaner.scan_and_report()

        self.assertEqual(len(report["to_delete"]), 1)
        self.assertEqual(report["to_delete"][0]["category"], "incomplete")
        self.assertIn("run_summary.json", report["to_delete"][0]["reason"])

    def test_detect_error_log(self):
        run_id = self._get_recent_run_id()
        self._create_run_dir("TestExperiment", run_id, add_error_log=True)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir))
        report = cleaner.scan_and_report()

        self.assertEqual(len(report["to_delete"]), 1)
        self.assertEqual(report["to_delete"][0]["category"], "failed")
        self.assertIn("error.log", report["to_delete"][0]["reason"])

    def test_detect_expired_run(self):
        run_id = self._get_old_run_id()
        self._create_run_dir("TestExperiment", run_id)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), expire_days=30)
        report = cleaner.scan_and_report()

        self.assertEqual(len(report["to_archive"]), 1)
        self.assertEqual(report["to_archive"][0]["category"], "expired")

    def test_keep_valid_recent_run(self):
        run_id = self._get_recent_run_id()
        self._create_run_dir("TestExperiment", run_id)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), expire_days=30)
        report = cleaner.scan_and_report()

        self.assertEqual(len(report["to_keep"]), 1)
        self.assertEqual(len(report["to_delete"]), 0)
        self.assertEqual(len(report["to_archive"]), 0)

    def test_dry_run_does_not_delete(self):
        run_id = self._get_recent_run_id()
        run_dir = self._create_run_dir("TestExperiment", run_id, has_model=False)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), dry_run=True)
        stats = cleaner.clean()

        self.assertTrue(run_dir.exists())
        self.assertEqual(stats["deleted"], 0)

    def test_actual_delete_incomplete(self):
        run_id = self._get_recent_run_id()
        run_dir = self._create_run_dir("TestExperiment", run_id, has_model=False)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir))
        stats = cleaner.clean()

        self.assertFalse(run_dir.exists())
        self.assertEqual(stats["deleted"], 1)

    def test_actual_archive_expired(self):
        run_id = self._get_old_run_id()
        run_dir = self._create_run_dir("TestExperiment", run_id)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), expire_days=30)
        stats = cleaner.clean()

        self.assertFalse(run_dir.exists())
        self.assertEqual(stats["archived"], 1)

        archived_path = self.archive_dir / "expired" / "TestExperiment" / run_id
        self.assertTrue(archived_path.exists())

    def test_cleanup_record_generated(self):
        run_id1 = self._get_recent_run_id()
        run_id2 = self._get_old_run_id()
        run_id3 = self._get_recent_run_id()
        self._create_run_dir("TestExperiment1", run_id1, has_model=False)
        self._create_run_dir("TestExperiment2", run_id2)
        self._create_run_dir("TestExperiment3", run_id3)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), expire_days=30)
        stats = cleaner.clean()

        self.assertIn("record_file", stats)
        record_file = Path(stats["record_file"])
        self.assertTrue(record_file.exists())

        with open(record_file, "r") as f:
            record = json.load(f)

        self.assertEqual(record["total_processed"], 3)
        self.assertEqual(record["deleted"], 1)
        self.assertEqual(record["archived"], 1)
        self.assertEqual(record["skipped"], 1)
        self.assertEqual(len(record["details"]), 3)

    def test_custom_expire_days(self):
        run_id = self._get_old_run_id()
        self._create_run_dir("TestExperiment", run_id)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), expire_days=90)
        report = cleaner.scan_and_report()

        self.assertEqual(len(report["to_keep"]), 1)

    def test_multiple_experiments(self):
        now = datetime.now()
        run_id1 = (now - timedelta(seconds=3)).strftime('%m%d_%H%M%S')
        run_id2 = (now - timedelta(days=60)).strftime('%m%d_%H%M%S')
        run_id3 = (now - timedelta(seconds=2)).strftime('%m%d_%H%M%S')
        run_id4 = (now - timedelta(seconds=1)).strftime('%m%d_%H%M%S')
        self._create_run_dir("ExpA", run_id1, has_model=False)
        self._create_run_dir("ExpB", run_id2)
        self._create_run_dir("ExpA", run_id3)
        self._create_run_dir("ExpB", run_id4)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), expire_days=30)
        report = cleaner.scan_and_report()

        self.assertEqual(report["total_runs"], 4)
        self.assertEqual(len(report["to_delete"]), 1)
        self.assertEqual(len(report["to_archive"]), 1)
        self.assertEqual(len(report["to_keep"]), 2)

    def test_skip_delete_option(self):
        run_id = self._get_recent_run_id()
        self._create_run_dir("TestExperiment", run_id, has_model=False)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir))
        stats = cleaner.clean(delete_incomplete=False, archive_expired=True)

        self.assertEqual(stats["deleted"], 0)
        self.assertEqual(stats["kept"], 1)

    def test_skip_archive_option(self):
        run_id = self._get_old_run_id()
        self._create_run_dir("TestExperiment", run_id)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir), expire_days=30)
        stats = cleaner.clean(delete_incomplete=True, archive_expired=False)

        self.assertEqual(stats["archived"], 0)
        self.assertEqual(stats["kept"], 1)

    def test_delete_failed_run_with_error_log(self):
        run_id = self._get_recent_run_id()
        run_dir = self._create_run_dir("TestExperiment", run_id, add_error_log=True)

        cleaner = RunCleaner(saved_dir=str(self.saved_dir), archive_dir=str(self.archive_dir))
        stats = cleaner.clean()

        self.assertFalse(run_dir.exists())
        self.assertEqual(stats["deleted"], 1)


if __name__ == "__main__":
    unittest.main()
