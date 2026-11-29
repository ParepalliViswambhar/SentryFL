#!/usr/bin/env python3
"""
Test script for reproducibility utilities

This script verifies that:
1. Random seed setting works correctly
2. System information logging captures all details
3. Reproducibility reports are generated correctly
"""

import sys
import os
import tempfile
from pathlib import Path

# Add repository root directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentryfl.utils.reproducibility import ReproducibilityManager, set_global_seed
import torch
import numpy as np


def test_seed_setting():
    """Test that seed setting produces reproducible results"""
    set_global_seed(42)

    py_rand1 = [np.random.randint(0, 100) for _ in range(5)]
    np_rand1 = np.random.randn(3)
    torch_rand1 = torch.randn(3)

    set_global_seed(42)

    py_rand2 = [np.random.randint(0, 100) for _ in range(5)]
    np_rand2 = np.random.randn(3)
    torch_rand2 = torch.randn(3)

    assert py_rand1 == py_rand2
    assert np.allclose(np_rand1, np_rand2)
    assert torch.allclose(torch_rand1, torch_rand2)


def test_system_info_logging():
    """Test system information logging"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        manager = ReproducibilityManager(seed=42, log_dir=tmp_dir)
        system_info = manager.get_system_info()
        assert "python" in system_info
        assert "libraries" in system_info
        assert "hardware" in system_info
        assert system_info["seed"] == 42

        output_path = manager.log_system_info()
        assert Path(output_path).exists()


def test_reproducibility_report():
    """Test reproducibility report generation"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        manager = ReproducibilityManager(seed=42, log_dir=tmp_dir)
        manager.set_seed()
        manager.get_system_info()

        experiment_config = {
            "experiment": {"name": "test_experiment", "seed": 42},
            "training": {"num_rounds": 100, "batch_size": 32},
            "privacy": {"enabled": True, "epsilon": 1.0},
        }

        report_path = manager.create_reproducibility_report(
            experiment_config=experiment_config,
            output_path=str(Path(tmp_dir) / "test_reproducibility_report.json"),
        )
        assert Path(report_path).exists()


def main():
    print("SentryFL Reproducibility Utilities Test Suite")
    print("=" * 80)

    checks = [
        ("Seed setting", test_seed_setting),
        ("System info logging", test_system_info_logging),
        ("Reproducibility report generation", test_reproducibility_report),
    ]

    passed = 0
    for label, fn in checks:
        try:
            fn()
            print(f"[PASS] {label}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {label}: {exc}")

    print("=" * 80)
    print(f"Tests passed: {passed}/{len(checks)}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
