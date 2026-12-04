"""Direct S3 access to the Copernicus Data Space (CDSE) 'eodata' bucket.

Used instead of an s3fs mount of /eodata (whose cache can go stale). A product is
downloaded to a local folder with only the files s1_ice_swell reads (manifest, annotation,
calibration and noise XML, measurement GeoTIFFs), then removed after use.

Credentials: ~/.cdse_s3 with one line ACCESS_KEY:SECRET_KEY (CDSE S3 keys manager).
usage: python -m s1_ice_swell.s3 PRODUCT_OR_PATH DEST_DIR   (prints the local SAFE path)
"""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import sys

ENDPOINT = "https://eodata.dataspace.copernicus.eu"
BUCKET = "eodata"
KEEP = re.compile(r"/(manifest\.safe|annotation/[^/]+\.xml|calibration/[^/]+\.xml|"
                  r"measurement/[^/]+\.tiff?)$")


def client(cred_file="~/.cdse_s3"):
    import boto3
    from botocore.config import Config

    key, secret = open(os.path.expanduser(cred_file)).read().strip().split(":")[:2]
    return boto3.client("s3", endpoint_url=ENDPOINT, aws_access_key_id=key,
                        aws_secret_access_key=secret, region_name="default",
                        config=Config(retries={"max_attempts": 8, "mode": "standard"}))


def product_prefix(product):
    """S3 prefix of a product, from a /eodata/... path or a SAFE name (IW GRDH COG)."""
    p = product.rstrip("/")
    if p.startswith("/eodata/"):
        return p[len("/eodata/"):] + "/"
    name = os.path.basename(p)
    m = re.search(r"_(\d{4})(\d{2})(\d{2})T\d{6}_", name)
    if not m:
        raise ValueError("cannot date %s" % name)
    kind = "IW_GRDH_1S-COG" if name.endswith("_COG.SAFE") else "IW_GRDH_1S"
    return "Sentinel-1/SAR/%s/%s/%s/%s/%s/" % (kind, *m.groups(), name)


def find_product(stamp, s3=None, kind="IW_GRDH_1S-COG"):
    """SAFE prefix of the product starting at ``stamp`` (YYYYMMDDTHHMMSS), any S1 unit."""
    s3 = s3 or client()
    d = stamp[:8]
    pre = "Sentinel-1/SAR/%s/%s/%s/%s/" % (kind, d[:4], d[4:6], d[6:])
    r = s3.list_objects_v2(Bucket=BUCKET, Prefix=pre, Delimiter="/")
    for cp in r.get("CommonPrefixes", []):
        if re.search(r"_IW_GRDH_1SD._%s_" % stamp, cp["Prefix"]):
            return cp["Prefix"]
    raise FileNotFoundError("no %s product starting %s" % (kind, stamp))


def fetch(product, dest, s3=None):
    """Download the needed files of ``product`` (path, SAFE name or S3 prefix) into ``dest``;
    returns the local .SAFE folder."""
    s3 = s3 or client()
    pre = product if product.startswith("Sentinel-1/") else product_prefix(product)
    safe = pre.rstrip("/").split("/")[-1]
    local = os.path.join(dest, safe)
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=pre):
        keys += [(o["Key"], o["Size"]) for o in page.get("Contents", []) if KEEP.search(o["Key"])]
    if not any("/measurement/" in k for k, _ in keys):
        raise FileNotFoundError("no measurement file under s3://%s/%s" % (BUCKET, pre))
    for key, size in keys:
        out = os.path.join(local, key[len(pre):])
        if os.path.exists(out) and os.path.getsize(out) == size:
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        s3.download_file(BUCKET, key, out + ".part")
        os.replace(out + ".part", out)
    return local


@contextlib.contextmanager
def local_product(product, dest, s3=None, keep=False):
    """Context manager: fetched local SAFE path, removed on exit unless ``keep``."""
    local = fetch(product, dest, s3)
    try:
        yield local
    finally:
        if not keep:
            shutil.rmtree(local, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(fetch(sys.argv[1], sys.argv[2]))
