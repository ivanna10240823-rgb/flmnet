r"""Helpers shared by the scripts. Imports neither torch nor flmnet."""
import hashlib


def md5_file(path, chunk=1 << 22):
    """Hex md5 of a file, read in 4 MiB blocks (the block size does not change the result)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()
