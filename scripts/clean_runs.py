#!/usr/bin/env python
import argparse
import sys
import importlib.util
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

spec = importlib.util.spec_from_file_location(
    "run_cleaner",
    project_root / "utils" / "run_cleaner.py"
)
run_cleaner_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cleaner_module)
RunCleaner = run_cleaner_module.RunCleaner


def main():
    parser = argparse.ArgumentParser(
        description='Clean and archive saved experiment runs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Scan only, no changes
  python scripts/clean_runs.py --scan

  # Dry run (preview changes without executing)
  python scripts/clean_runs.py --dry-run

  # Clean with custom expiration (15 days)
  python scripts/clean_runs.py --expire-days 15

  # Only delete incomplete/failed runs, don't archive expired ones
  python scripts/clean_runs.py --no-archive

  # Only archive expired runs, don't delete incomplete ones
  python scripts/clean_runs.py --no-delete

  # Custom directories
  python scripts/clean_runs.py --saved-dir ./saved --archive-dir ./my_archive
        """
    )

    parser.add_argument(
        '--scan',
        action='store_true',
        help='Scan and report only, no changes made'
    )

    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview actions without actually making changes'
    )

    parser.add_argument(
        '--saved-dir',
        type=str,
        default='saved',
        help='Directory containing saved runs (default: saved)'
    )

    parser.add_argument(
        '--archive-dir',
        type=str,
        default='archive',
        help='Directory to archive expired runs (default: archive)'
    )

    parser.add_argument(
        '--expire-days',
        type=int,
        default=30,
        help='Number of days after which runs are considered expired (default: 30)'
    )

    parser.add_argument(
        '--no-delete',
        action='store_true',
        help='Skip deletion of incomplete and failed runs'
    )

    parser.add_argument(
        '--no-archive',
        action='store_true',
        help='Skip archiving of expired runs'
    )

    parser.add_argument(
        '--log-file',
        type=str,
        default=None,
        help='Path to log file (optional)'
    )

    args = parser.parse_args()

    cleaner = RunCleaner(
        saved_dir=args.saved_dir,
        archive_dir=args.archive_dir,
        expire_days=args.expire_days,
        dry_run=args.dry_run,
        log_file=args.log_file
    )

    if args.scan:
        report = cleaner.scan_and_report()
        print("\n=== Detailed Report ===")
        if report["to_delete"]:
            print(f"\n--- To Delete ({len(report['to_delete'])}):")
            for item in report["to_delete"]:
                print(f"  {item['path']}")
                print(f"    Category: {item['category']}")
                print(f"    Reason: {item['reason']}")
        if report["to_archive"]:
            print(f"\n--- To Archive ({len(report['to_archive'])}):")
            for item in report["to_archive"]:
                print(f"  {item['path']}")
                print(f"    Category: {item['category']}")
                print(f"    Reason: {item['reason']}")
        if report["to_keep"]:
            print(f"\n--- To Keep ({len(report['to_keep'])}):")
            for item in report["to_keep"]:
                print(f"  {item['path']}")
    else:
        stats = cleaner.clean(
            delete_incomplete=not args.no_delete,
            archive_expired=not args.no_archive
        )
        print(f"\n=== Cleanup Summary ===")
        print(f"Archived: {stats['archived']}")
        print(f"Deleted: {stats['deleted']}")
        print(f"Kept: {stats['kept']}")
        print(f"Failed: {stats['failed']}")
        print(f"Record: {stats['record_file']}")


if __name__ == '__main__':
    main()
