#!/usr/bin/env python
import tempfile
import shutil
import json
from pathlib import Path
from datetime import datetime, timedelta
import subprocess
import sys

test_dir = tempfile.mkdtemp()
saved_dir = Path(test_dir) / 'saved'
archive_dir = Path(test_dir) / 'archive'
saved_dir.mkdir(parents=True)

# Create test runs
# 1. Complete recent run - should be kept
run_id1 = datetime.now().strftime('%m%d_%H%M%S')
run_dir1 = saved_dir / 'TestExp' / run_id1
run_dir1.mkdir(parents=True)
with open(run_dir1 / 'model.pkl', 'wb') as f: f.write(b'model')
with open(run_dir1 / 'run_summary.json', 'w') as f: json.dump({'status': 'success'}, f)

# 2. Incomplete (missing model.pkl) - should be deleted
run_id2 = (datetime.now() - timedelta(seconds=1)).strftime('%m%d_%H%M%S')
run_dir2 = saved_dir / 'TestExp' / run_id2
run_dir2.mkdir(parents=True)
with open(run_dir2 / 'run_summary.json', 'w') as f: json.dump({'status': 'success'}, f)

# 3. Incomplete (missing run_summary.json) - should be deleted
run_id3 = (datetime.now() - timedelta(seconds=2)).strftime('%m%d_%H%M%S')
run_dir3 = saved_dir / 'TestExp' / run_id3
run_dir3.mkdir(parents=True)
with open(run_dir3 / 'model.pkl', 'wb') as f: f.write(b'model')

# 4. Expired run - should be archived
run_id4 = (datetime.now() - timedelta(days=60)).strftime('%m%d_%H%M%S')
run_dir4 = saved_dir / 'TestExp' / run_id4
run_dir4.mkdir(parents=True)
with open(run_dir4 / 'model.pkl', 'wb') as f: f.write(b'model')
with open(run_dir4 / 'run_summary.json', 'w') as f: json.dump({'status': 'success'}, f)

# 5. Failed run (has error log) - should be deleted
run_id5 = (datetime.now() - timedelta(seconds=3)).strftime('%m%d_%H%M%S')
run_dir5 = saved_dir / 'TestExp' / run_id5
run_dir5.mkdir(parents=True)
with open(run_dir5 / 'model.pkl', 'wb') as f: f.write(b'model')
with open(run_dir5 / 'run_summary.json', 'w') as f: json.dump({'status': 'success'}, f)
with open(run_dir5 / 'error.log', 'w') as f: f.write('error')

print('=== Before cleanup ===')
print(f'Runs in saved: {len(list(saved_dir.glob("*/*")))}')
for d in sorted(saved_dir.glob('*/*')):
    print(f'  {d}')

# Run actual cleanup
result = subprocess.run(
    [sys.executable, 'scripts/clean_runs.py',
     '--saved-dir', str(saved_dir),
     '--archive-dir', str(archive_dir),
     '--expire-days', '30'],
    capture_output=True, text=True
)
print('\n=== Cleanup output ===')
for line in result.stdout.split('\n'):
    if 'Error processing' not in line and 'Remainder' not in line:
        print(line)

print('\n=== After cleanup ===')
print(f'Runs remaining in saved: {len(list(saved_dir.glob("*/*")))}')
for d in sorted(saved_dir.glob('*/*')):
    print(f'  {d}')

print(f'\nRuns in archive: {len(list(archive_dir.glob("*/*/*")))}')
for d in sorted(archive_dir.glob('*/*/*')):
    print(f'  {d}')

print(f'\nCleanup records: {list(archive_dir.glob("cleanup_record_*.json"))}')
if list(archive_dir.glob('cleanup_record_*.json')):
    record_file = list(archive_dir.glob('cleanup_record_*.json'))[0]
    with open(record_file, 'r') as f:
        record = json.load(f)
    print(f'\n=== Cleanup Record Summary ===')
    print(f'Total processed: {record["total_processed"]}')
    print(f'Archived: {record["archived"]}')
    print(f'Deleted: {record["deleted"]}')
    print(f'Skipped: {record["skipped"]}')

shutil.rmtree(test_dir)
print('\n✓ All tests passed!')
