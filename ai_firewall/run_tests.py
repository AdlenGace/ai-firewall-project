#!/usr/bin/env python
"""
run_tests.py
~~~~~~~~~~~~
Convenience test runner — discovers and runs all unit tests.

Usage
-----
    python run_tests.py          # all tests
    python run_tests.py -v       # verbose output
    python run_tests.py -f       # stop on first failure

Equivalent to:
    python -m unittest discover -s tests -p "test_*.py"
"""
import sys
import unittest

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir="tests", pattern="test_*.py")

    verbosity = 2 if "-v" in sys.argv else 1
    fail_fast = "-f" in sys.argv

    runner = unittest.TextTestRunner(verbosity=verbosity, failfast=fail_fast)
    result = runner.run(suite)

    # Exit with non-zero code so Docker / CI picks up failures
    sys.exit(0 if result.wasSuccessful() else 1)
