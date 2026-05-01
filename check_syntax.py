#!/usr/bin/env python
import ast
import sys

try:
    with open('camera_detect.py', 'r') as f:
        ast.parse(f.read())
    print("✓ camera_detect.py syntax is valid")
    sys.exit(0)
except SyntaxError as e:
    print(f"✗ Syntax error in camera_detect.py:")
    print(f"  Line {e.lineno}: {e.msg}")
    print(f"  {e.text}")
    sys.exit(1)
