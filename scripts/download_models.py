#!/usr/bin/env python3
"""Download the models that training starts from into models/. The Google Drive folder is the only source.

    python3 scripts/download_models.py           # only the files that are missing
    python3 scripts/download_models.py --force   # replace all of them

Stops with an error, and leaves models/ as it was, unless every file arrived. If configs/model_checksums.txt
exists (`sha256sum` format), every downloaded file must also match its line there.
"""
import argparse
import hashlib
import os
import sys
import tempfile
import zipfile

from chessai.utils.paths import MODEL_DIR, ROOT

FOLDER_ID = "1J_cfNiIusiVMhUjTZ0rI80gpKo3XEu_u"   # "VastAI"
# The champion comes last: the launcher takes its presence to mean that the download is complete.
FILES = ("candidate.pth", "swa_model.pth", "pretrained_anchor.pth", "pretrained.pth", "best_model.pth")
CHECKSUMS = os.path.join(ROOT, "configs", "model_checksums.txt")


def read_checksums():
    if not os.path.exists(CHECKSUMS):
        return None
    with open(CHECKSUMS) as f:
        return {name.lstrip("*"): digest for digest, name in (line.split() for line in f if line.strip())}


def verify(path, checksums):
    name = os.path.basename(path)
    if not zipfile.is_zipfile(path):     # torch.save writes a zip; a Drive error page is not one
        sys.exit(f"ERROR: {name} from Google Drive is not a PyTorch file.")
    if checksums is None:
        return "not checked, no configs/model_checksums.txt"
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            sha256.update(block)
    digest = sha256.hexdigest()
    if checksums.get(name) != digest:
        sys.exit(f"ERROR: {name} from Google Drive has SHA-256 {digest}, "
                 f"but configs/model_checksums.txt says {checksums.get(name, 'nothing about it')}.")
    return "SHA-256 matches"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download and replace files that already exist")
    args = parser.parse_args()
    wanted = [f for f in FILES if args.force or not os.path.exists(os.path.join(MODEL_DIR, f))]
    if not wanted:
        print(f"All {len(FILES)} models are in {MODEL_DIR}.")
        return

    import gdown
    print(f"Downloading from Google Drive: {', '.join(wanted)}")
    os.makedirs(MODEL_DIR, exist_ok=True)
    checksums = read_checksums()
    # Staged beside the target, so the final move is a rename and a failure leaves models/ untouched.
    with tempfile.TemporaryDirectory(prefix=".download-", dir=MODEL_DIR) as stage:
        try:
            ids = {f.path: f.id for f in gdown.download_folder(id=FOLDER_ID, skip_download=True, quiet=True) or []}
            if missing := [f for f in wanted if f not in ids]:
                sys.exit(f"ERROR: not in the Google Drive folder {FOLDER_ID}: {', '.join(missing)}")
            for name in wanted:
                path = os.path.join(stage, name)
                if not gdown.download(id=ids[name], output=path) or not os.path.exists(path):
                    sys.exit(f"ERROR: Google Drive did not deliver {name}.")
                print(f"  {name}: {os.path.getsize(path) / 1e6:.0f} MB, {verify(path, checksums)}")
        except Exception as e:
            sys.exit(f"ERROR: the Google Drive download failed: {e}")
        for name in wanted:
            os.replace(os.path.join(stage, name), os.path.join(MODEL_DIR, name))
    print(f"Saved in {MODEL_DIR}.")


if __name__ == "__main__":
    main()
