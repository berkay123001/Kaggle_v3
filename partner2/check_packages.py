import sys
import importlib.util

packages = ['scanpy', 'torch', 'pandas', 'numpy', 'scipy', 'sklearn']
status = {}

for pkg in packages:
    spec = importlib.util.find_spec(pkg)
    if spec is None:
        status[pkg] = "Not Found"
    else:
        status[pkg] = "Found"

print("Package Status:")
for k, v in status.items():
    print(f"{k}: {v}")
