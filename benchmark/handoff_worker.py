"""Private consumer. Invoked with -I in an empty directory, no user code loaded."""

import json
import resource
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (75, 75))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmark.handoff import MAX_BYTES, module
    from benchmark.study import decode

    def no_network(event, args):
        if event in {
            "socket.connect",
            "socket.bind",
            "socket.getaddrinfo",
            "socket.sendto",
        }:
            raise PermissionError("network unavailable to numeric consumer")

    sys.addaudithook(no_network)
    task, seed, answer, context = json.loads(sys.stdin.buffer.readline())
    case = SimpleNamespace(answer=answer, group_context=context)
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized handoff")
        payload = decode(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("expected object")
    except (ValueError, RecursionError):
        result = (False, "invalid_transport")
    else:
        result = module(task).check(payload, case, seed)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
