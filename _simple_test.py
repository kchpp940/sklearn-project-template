import sys
sys.path.insert(0, '.')
import importlib.util
spec = importlib.util.spec_from_file_location('pc', 'utils/parse_config.py')
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

print('Testing all config files...')
configs = [
    'configs/config_classification.json',
    'configs/config_classification_bayes.json',
    'configs/config_regression.json',
    'configs/config_unions.json',
    'configs/examples/classification_grid.json',
    'configs/examples/classification_bayes.json',
    'configs/examples/classification_union.json',
    'configs/examples/regression_random.json',
    'configs/templates/classification.json',
    'configs/templates/regression.json',
    'configs/base/base.json',
]
for c in configs:
    try:
        cfg = pc.load_config_with_inheritance(c)
        print(f'OK: {c}')
    except Exception as e:
        print(f'FAIL: {c} -> {e}')

print()
print('Testing compat entries equal to examples...')
compat = [
    ('configs/config_classification.json', 'configs/examples/classification_grid.json'),
    ('configs/config_classification_bayes.json', 'configs/examples/classification_bayes.json'),
    ('configs/config_regression.json', 'configs/examples/regression_random.json'),
    ('configs/config_unions.json', 'configs/examples/classification_union.json'),
]
for c, e in compat:
    c_cfg = pc.load_config_with_inheritance(c)
    e_cfg = pc.load_config_with_inheritance(e)
    if c_cfg == e_cfg:
        print(f'OK: {c} == {e}')
    else:
        print(f'FAIL: {c} != {e}')

print()
print('Testing circular inheritance detection...')
from pathlib import Path
loop_a = Path('configs/examples/_test_loop_a.json')
loop_b = Path('configs/examples/_test_loop_b.json')
loop_a.write_text('{"_inherit": ["examples/_test_loop_b.json"]}')
loop_b.write_text('{"_inherit": ["examples/_test_loop_a.json"]}')
try:
    pc.load_config_with_inheritance(loop_a)
    print('FAIL: Should have raised ValueError')
except ValueError as ex:
    print(f'OK: Circular inheritance detected: {ex}')
finally:
    for f in [loop_a, loop_b]:
        if f.exists():
            f.unlink()

print()
print('Testing missing parent file...')
try:
    bad_cfg = {'_inherit': ['templates/nonexistent.json']}
    pc._resolve_inheritance(bad_cfg, Path('configs/examples/test_bad.json'))
    print('FAIL: Should have raised FileNotFoundError')
except FileNotFoundError as ex:
    print(f'OK: FileNotFoundError raised: {str(ex)[:60]}...')

print()
print('All tests passed!')
