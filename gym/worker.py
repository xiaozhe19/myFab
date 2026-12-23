"""仿真子进程：从 stdin 逐行读 JSON 请求，往 stdout 逐行写 JSON 回复。由 env.py 启动。"""

from __future__ import annotations

import json
import sys
import traceback

from gym.obs import CR_EDGES
from gym.sim import FabSim


def main() -> None:
    replies = sys.stdout
    sys.stdout = sys.stderr  # 其他代码的 print 不能混进通信管道
    sim = FabSim()
    for line in sys.stdin:
        request = json.loads(line)
        op = request.pop("op")
        try:
            if op == "reset":
                reply = sim.reset(**request)
            elif op == "step":
                reply = sim.step(**request)
            elif op == "spec":  # 静态信息，在第一次 reset 之后问
                reply = {"schema": sim.encoder.tokenizer.schema(), "slack_buckets": len(CR_EDGES) + 1}
            else:
                raise ValueError(f"未知请求 {op!r}")
        except Exception:
            reply = {"error": traceback.format_exc()}
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
