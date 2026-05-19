import os
import json
import shutil
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional


class RunCleaner:
    def __init__(
        self,
        saved_dir: str = "saved",
        archive_dir: str = "archive",
        expire_days: int = 30,
        dry_run: bool = False,
        log_file: Optional[str] = None
    ):
        self.saved_dir = Path(saved_dir)
        self.archive_dir = Path(archive_dir)
        self.expire_days = expire_days
        self.dry_run = dry_run
        self.logger = self._setup_logger(log_file)
        self.cleanup_record: List[Dict] = []

    def _setup_logger(self, log_file: Optional[str]) -> logging.Logger:
        logger = logging.getLogger('RunCleaner')
        logger.setLevel(logging.INFO)

        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        return logger

    def _parse_run_id_timestamp(self, run_id: str) -> Optional[datetime]:
        try:
            return datetime.strptime(run_id, '%m%d_%H%M%S')
        except ValueError:
            return None

    def _get_run_dirs(self) -> List[Path]:
        run_dirs = []
        if not self.saved_dir.exists():
            self.logger.warning(f"Saved directory {self.saved_dir} does not exist")
            return run_dirs

        for exper_dir in self.saved_dir.iterdir():
            if not exper_dir.is_dir():
                continue
            for run_dir in exper_dir.iterdir():
                if run_dir.is_dir():
                    run_dirs.append(run_dir)
        return run_dirs

    def _is_incomplete(self, run_dir: Path) -> Tuple[bool, str]:
        model_pkl = run_dir / 'model.pkl'
        run_summary_json = run_dir / 'run_summary.json'

        missing_files = []
        if not model_pkl.exists():
            missing_files.append('model.pkl')
        if not run_summary_json.exists():
            missing_files.append('run_summary.json')

        if missing_files:
            return True, f"Missing files: {', '.join(missing_files)}"

        return False, ""

    def _is_failed(self, run_dir: Path) -> Tuple[bool, str]:
        error_files = list(run_dir.glob('*error*.log')) + list(run_dir.glob('*error*.txt'))
        if error_files:
            return True, f"Found error log files: {[f.name for f in error_files]}"

        return False, ""

    def _is_expired(self, run_dir: Path) -> Tuple[bool, str]:
        cutoff_date = datetime.now() - timedelta(days=self.expire_days)

        run_id = run_dir.name
        run_time = self._parse_run_id_timestamp(run_id)
        if run_time:
            current_year = datetime.now().year
            run_time = run_time.replace(year=current_year)
            if run_time < cutoff_date:
                return True, f"Run timestamp {run_id} older than {self.expire_days} days"

        try:
            mtime = datetime.fromtimestamp(run_dir.stat().st_mtime)
            if mtime < cutoff_date:
                return True, f"Directory modified on {mtime.strftime('%Y-%m-%d')}, older than {self.expire_days} days"
        except OSError:
            pass

        return False, ""

    def _should_delete(self, run_dir: Path) -> Tuple[bool, str, str]:
        is_incomplete, reason_incomplete = self._is_incomplete(run_dir)
        if is_incomplete:
            return True, "incomplete", reason_incomplete

        is_failed, reason_failed = self._is_failed(run_dir)
        if is_failed:
            return True, "failed", reason_failed

        return False, "", ""

    def _should_archive(self, run_dir: Path) -> Tuple[bool, str, str]:
        is_expired, reason_expired = self._is_expired(run_dir)
        if is_expired:
            return True, "expired", reason_expired

        return False, "", ""

    def _move_to_archive(self, run_dir: Path, category: str, reason: str) -> bool:
        if self.dry_run:
            self.logger.info(f"[DRY RUN] Would archive {run_dir} ({category}): {reason}")
            return True

        try:
            exper_name = run_dir.parent.name
            target_dir = self.archive_dir / category / exper_name
            target_dir.mkdir(parents=True, exist_ok=True)

            target_path = target_dir / run_dir.name
            if target_path.exists():
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                target_path = target_dir / f"{run_dir.name}_{timestamp}"

            shutil.move(str(run_dir), str(target_path))
            self.logger.info(f"Archived {run_dir} -> {target_path} ({category}): {reason}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to archive {run_dir}: {e}")
            return False

    def _delete_run(self, run_dir: Path, category: str, reason: str) -> bool:
        if self.dry_run:
            self.logger.info(f"[DRY RUN] Would delete {run_dir} ({category}): {reason}")
            return True

        try:
            shutil.rmtree(run_dir)
            self.logger.info(f"Deleted {run_dir} ({category}): {reason}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete {run_dir}: {e}")
            return False

    def _save_cleanup_record(self, output_dir: Optional[Path] = None) -> Path:
        if output_dir is None:
            output_dir = self.archive_dir

        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        record_file = output_dir / f"cleanup_record_{timestamp}.json"

        record = {
            "cleanup_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "saved_dir": str(self.saved_dir),
            "archive_dir": str(self.archive_dir),
            "expire_days": self.expire_days,
            "dry_run": self.dry_run,
            "total_processed": len(self.cleanup_record),
            "archived": sum(1 for r in self.cleanup_record if r['action'] == 'archive'),
            "deleted": sum(1 for r in self.cleanup_record if r['action'] == 'delete'),
            "skipped": sum(1 for r in self.cleanup_record if r['action'] == 'keep'),
            "details": self.cleanup_record
        }

        with open(record_file, 'w') as f:
            json.dump(record, f, indent=4)

        self.logger.info(f"Cleanup record saved to {record_file}")
        return record_file

    def scan_and_report(self) -> Dict:
        run_dirs = self._get_run_dirs()
        report = {
            "total_runs": len(run_dirs),
            "to_archive": [],
            "to_delete": [],
            "to_keep": []
        }

        for run_dir in run_dirs:
            should_delete, del_category, del_reason = self._should_delete(run_dir)
            should_archive, arch_category, arch_reason = self._should_archive(run_dir)

            run_info = {
                "path": str(run_dir),
                "experiment": run_dir.parent.name,
                "run_id": run_dir.name
            }

            if should_delete:
                run_info["category"] = del_category
                run_info["reason"] = del_reason
                report["to_delete"].append(run_info)
            elif should_archive:
                run_info["category"] = arch_category
                run_info["reason"] = arch_reason
                report["to_archive"].append(run_info)
            else:
                report["to_keep"].append(run_info)

        self.logger.info(f"Scan complete: {len(run_dirs)} total runs found")
        self.logger.info(f"  - To archive: {len(report['to_archive'])}")
        self.logger.info(f"  - To delete: {len(report['to_delete'])}")
        self.logger.info(f"  - To keep: {len(report['to_keep'])}")

        return report

    def clean(self, delete_incomplete: bool = True, archive_expired: bool = True) -> Dict:
        run_dirs = self._get_run_dirs()
        self.logger.info(f"Starting cleanup of {len(run_dirs)} runs in {self.saved_dir}")
        self.logger.info(f"Configuration: expire_days={self.expire_days}, dry_run={self.dry_run}")

        stats = {"archived": 0, "deleted": 0, "kept": 0, "failed": 0}

        for run_dir in run_dirs:
            run_info = {
                "path": str(run_dir),
                "experiment": run_dir.parent.name,
                "run_id": run_dir.name,
                "action": "keep",
                "category": None,
                "reason": None,
                "success": True
            }

            should_delete, del_category, del_reason = self._should_delete(run_dir)
            should_archive, arch_category, arch_reason = self._should_archive(run_dir)

            if should_delete and delete_incomplete:
                run_info["action"] = "delete"
                run_info["category"] = del_category
                run_info["reason"] = del_reason
                success = self._delete_run(run_dir, del_category, del_reason)
                run_info["success"] = success
                if success and not self.dry_run:
                    stats["deleted"] += 1
                elif not success:
                    stats["failed"] += 1
                elif self.dry_run:
                    stats["kept"] += 1
            elif should_archive and archive_expired:
                run_info["action"] = "archive"
                run_info["category"] = arch_category
                run_info["reason"] = arch_reason
                success = self._move_to_archive(run_dir, arch_category, arch_reason)
                run_info["success"] = success
                if success and not self.dry_run:
                    stats["archived"] += 1
                elif not success:
                    stats["failed"] += 1
                elif self.dry_run:
                    stats["kept"] += 1
            else:
                stats["kept"] += 1

            self.cleanup_record.append(run_info)

        self.logger.info(f"Cleanup complete: archived={stats['archived']}, deleted={stats['deleted']}, kept={stats['kept']}, failed={stats['failed']}")

        record_file = self._save_cleanup_record()
        stats["record_file"] = str(record_file)

        return stats
