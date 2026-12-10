import argparse
import os
import urllib.request

from pxr import Sdf, UsdUtils

parser = argparse.ArgumentParser(description="Download a USD asset and every file it references.")
parser.add_argument("base", help="Asset root URL, e.g. .../Assets/Isaac/6.2/Isaac")
parser.add_argument("asset", help="Path of the asset under the root.")
parser.add_argument("out", help="Local folder that mirrors the asset root.")
args = parser.parse_args()

seen, missing = set(), []


def fetch(rel):
    rel = os.path.normpath(rel).replace(os.sep, "/")
    if rel in seen or rel.startswith(".."):
        return
    seen.add(rel)
    dst = os.path.join(args.out, rel)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            urllib.request.urlretrieve(f"{args.base.rstrip('/')}/{rel}", dst + ".part")
            os.replace(dst + ".part", dst)
        except Exception as err:
            missing.append(f"{rel}: {err}")
            return
    if not rel.endswith((".usd", ".usda", ".usdc")) or Sdf.Layer.FindOrOpen(dst) is None:
        return
    for group in UsdUtils.ExtractExternalReferences(dst):
        for dep in group:
            if "://" not in dep and not dep.startswith("/"):
                fetch(os.path.join(os.path.dirname(rel), dep))


fetch(args.asset)
print(f"{len(seen)} files under {args.out}; {len(missing)} not on the server")
for m in missing:
    print("  missing", m)
