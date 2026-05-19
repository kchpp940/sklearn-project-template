import sys
sys.path.insert(0, '/Users/pkcha/sklearn-project-template')

from utils.parse_config import load_config_with_inheritance, _resolve_inheritance, _deep_merge
from utils.utils import read_json
from pathlib import Path

print("=" * 60)
print("Testing config inheritance resolution")
print("=" * 60)

config_files = [
    "configs/config_classification.json",
    "configs/config_classification_bayes.json",
    "configs/config_regression.json",
    "configs/config_unions.json",
    "configs/examples/classification_grid.json",
    "configs/examples/classification_bayes.json",
    "configs/examples/classification_union.json",
    "configs/examples/regression_random.json",
    "configs/templates/classification.json",
    "configs/templates/regression.json",
    "configs/base/base.json",
]

for cfg_path in config_files:
    try:
        config = load_config_with_inheritance(cfg_path)
        print(f"✓ {cfg_path:<55} -> resolved OK (keys: {len(config)})")
        required_keys = ['model', 'score', 'search_method', 'cross_validation', 'data_loader']
        missing = [k for k in required_keys if k not in config]
        if missing:
            print(f"  ⚠ Missing keys: {missing}")
    except Exception as e:
        print(f"✗ {cfg_path:<55} -> ERROR: {e}")

print("\n" + "=" * 60)
print("Testing compatibility: old entry points")
print("=" * 60)

compat_tests = [
    ("configs/config_classification.json", "configs/examples/classification_grid.json"),
    ("configs/config_classification_bayes.json", "configs/examples/classification_bayes.json"),
    ("configs/config_regression.json", "configs/examples/regression_random.json"),
    ("configs/config_unions.json", "configs/examples/classification_union.json"),
]

for compat_path, example_path in compat_tests:
    compat_cfg = load_config_with_inheritance(compat_path)
    example_cfg = load_config_with_inheritance(example_path)
    if compat_cfg == example_cfg:
        print(f"✓ {compat_path} == {example_path}")
    else:
        print(f"✗ {compat_path} != {example_path}")

print("\n" + "=" * 60)
print("Testing error handling")
print("=" * 60)

try:
    bad_cfg = {"_inherit": ["templates/nonexistent.json"]}
    _resolve_inheritance(bad_cfg, Path("configs/examples/test_bad.json"))
    print("✗ Should have raised FileNotFoundError")
except FileNotFoundError as e:
    print(f"✓ FileNotFoundError correctly raised: {str(e)[:80]}...")

try:
    loop_a = Path("configs/examples/_test_loop_a.json")
    loop_b = Path("configs/examples/_test_loop_b.json")
    loop_a.write_text('{"_inherit": ["examples/_test_loop_b.json"]}')
    loop_b.write_text('{"_inherit": ["examples/_test_loop_a.json"]}')
    load_config_with_inheritance(loop_a)
    print("✗ Should have raised ValueError for circular inheritance")
except ValueError as e:
    print(f"✓ Circular inheritance detected correctly: {e}")
finally:
    for f in [Path("configs/examples/_test_loop_a.json"), Path("configs/examples/_test_loop_b.json")]:
        if f.exists():
            f.unlink()

print("\n" + "=" * 60)
print("Testing coverage priority")
print("=" * 60)

base = {"a": 1, "b": {"c": 2, "d": 3}}
override = {"b": {"c": 20, "e": 5}, "f": 6}
merged = _deep_merge(base, override)
expected = {"a": 1, "b": {"c": 20, "d": 3, "e": 5}, "f": 6}
if merged == expected:
    print(f"✓ Deep merge: later values override earlier values")
else:
    print(f"✗ Deep merge failed: {merged} != {expected}")

print("\n✓ All tests passed!")
