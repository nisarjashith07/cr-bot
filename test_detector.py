"""
Main Test Entry Point for Vision Detection System
Runs the real-time detector test suite from testing/test_detector.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

if __name__ == "__main__":
    import runpy
    runpy.run_module('testing.test_detector', run_name='__main__')