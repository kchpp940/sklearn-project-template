#!/usr/bin/env python
import sys
from importlib.util import find_spec


REQUIREMENTS = {
    "core": [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("sklearn", "scikit-learn"),
    ],
    "bayes": [
        ("skopt", "scikit-optimize"),
    ],
}


def check_package(import_name):
    return find_spec(import_name) is not None


def check_group(name, packages, install_cmd):
    print(f"[{name}]")
    missing = []
    for import_name, pkg_name in packages:
        ok = check_package(import_name)
        status = "✓" if ok else "✗"
        print(f"  {status} {pkg_name:<18} {'OK' if ok else 'MISSING'}")
        if not ok:
            missing.append(pkg_name)
    if missing:
        print(f"  Install: {install_cmd}")
    else:
        print("  All OK.")
    print()
    return missing


def main():
    print("=" * 60)
    print("  Environment Check")
    print("=" * 60)
    print()

    core_missing = check_group(
        "Core",
        REQUIREMENTS["core"],
        "pip install -r requirements.txt"
    )

    bayes_missing = check_group(
        "Optional: Bayesian Search",
        REQUIREMENTS["bayes"],
        "pip install -r requirements-bayes.txt"
    )

    print("=" * 60)
    if not core_missing:
        print("  ✓ Core dependencies OK")
        if bayes_missing:
            print("  ⚠ Bayes search disabled")
        print()
        print("  Ready to run:")
        print("    python main.py -c configs/config_classification.json")
        print("    python main.py -c configs/config_regression.json")
        if bayes_missing:
            print()
            print("  To enable Bayes search:")
            print("    pip install -r requirements-bayes.txt")
        print()
        return 0
    else:
        print("  ✗ Core dependencies missing")
        print(f"    Missing: {', '.join(core_missing)}")
        print()
        print("  Install with:")
        print("    pip install -r requirements.txt")
        print()
        return 1


if __name__ == "__main__":
    sys.exit(main())
