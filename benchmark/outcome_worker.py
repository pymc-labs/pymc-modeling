"""Private isolated assessor worker for Protocol 5 (outcomes-v1).

Invoked with `python -I` in an empty temporary directory. Never imports or
executes participant code; receives declared artifact bytes over stdin and
dispatches to the trusted assessor module.
"""

import importlib
import json
import resource
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _install_guards() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (110, 110))

    blocked = {
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "socket.sendto",
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
    }

    def audit_guard(event, args):
        if event in blocked:
            raise PermissionError(f"blocked in isolated outcome assessor: {event}")

    sys.addaudithook(audit_guard)


def main() -> None:
    _install_guards()
    spec = spec_from_file_location("benchmark", Path(__file__).with_name("__init__.py"))
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)

    header_line = sys.stdin.buffer.readline()
    header = json.loads(header_line.decode("utf-8"))
    assessor_module = header["assessor_module"]
    if not isinstance(assessor_module, str) or not assessor_module.startswith(
        "benchmark.tasks."
    ):
        raise ValueError(f"disallowed assessor module: {assessor_module!r}")

    artifacts: dict[str, bytes] = {}
    statuses: dict[str, str] = {}
    for entry in header["artifacts"]:
        name = entry["name"]
        status = entry["status"]
        size = int(entry["size"])
        statuses[name] = status
        if size > 0:
            blob = sys.stdin.buffer.read(size)
            if len(blob) != size:
                raise ValueError(f"truncated artifact stream for {name}")
            artifacts[name] = blob

    mod = importlib.import_module(assessor_module)
    result = mod.evaluate(artifacts, statuses, header["hidden"], int(header["seed"]))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
