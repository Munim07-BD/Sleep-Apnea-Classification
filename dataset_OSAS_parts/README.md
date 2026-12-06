# dataset_OSAS.pickle (split)

The OSASUD pickle (3,280,142,234 bytes) is stored here gzip-compressed and split into 95 MiB parts,
because GitHub rejects files over 100 MB.

Rebuild it after cloning:

```
python dataset_OSAS_parts/restore.py
```

This writes `dataset_OSAS.pickle` to the repository root and checks its SHA-256
(`dbfac3e44ab7dcc0b05e68657b7dd90b21b8c47e8a23a8378bc10de9b81a343d`).

Manual alternative (Git Bash / Linux / macOS): `cat dataset_OSAS.pickle.gz.part* | gunzip > ../dataset_OSAS.pickle`

Load it with `scripts/safe_pickle.py`, not plain `pickle.load`.
