import py_compile, traceback, sys
try:
    py_compile.compile('camera_detect.py', doraise=True)
    print('Compiled OK')
except Exception:
    traceback.print_exc()
    sys.exit(1)
