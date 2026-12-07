"""Package identities visible to the controller or its isolated interpreter."""

import json
from importlib.metadata import distributions
from pathlib import Path
from re import sub


def packages():
    resolved = {}
    for dist in distributions():
        name = sub(r"[-_.]+", "-", dist.metadata["Name"].lower())
        if name not in resolved:
            resolved[name] = [dist.version, str(Path(dist.locate_file("")).resolve())]
    return resolved


if __name__ == "__main__":
    print(json.dumps(packages()))
