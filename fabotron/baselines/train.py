"""训练对照基线：和 fabotron.train 完全同一套训练流程，只把模型换成 BaselineFabotron。

    python -m fabotron.baselines.train --backbone mlp|transformer <fabotron.train 的其余参数>

不改 fabotron/train.py：调用它的 main() 期间，临时替换它模块里的几个名字，结束后还原。

    Fabotron       -> 建 BaselineFabotron(backbone=...)
    WINDOW         -> 基线的时间窗口（写进 config 的 architecture.temporal_window，读 checkpoint 时核对）
    parse_args     -> 结果里加 args.backbone（于是 config.json / best.pt 的 config 里有 "backbone"）
    source_hashes  -> 再加上 fabotron/baselines/*.py 的哈希
    write_json     -> 写 config.json 前把 architecture.backbone 的描述换成基线的
                      （这个 config 和之后存进 best.pt 的是同一个 dict，所以两处都对）
"""

import argparse
from contextlib import contextmanager
import hashlib
import sys

import fabotron.train as core
from fabotron.baselines import BACKBONES, DESCRIPTIONS, temporal_window
from fabotron.baselines.model import BaselineFabotron

PATCHED = ("Fabotron", "WINDOW", "parse_args", "source_hashes", "write_json")


def split_backbone(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), required=True)
    known, rest = parser.parse_known_args(argv)
    return known.backbone, rest


@contextmanager
def baseline_training(name):
    saved = {key: getattr(core, key) for key in PATCHED}

    def build(schema, coder, **model_config):
        return BaselineFabotron(schema, coder, backbone=name, **model_config)

    def parse_args(argv=None):
        args = saved["parse_args"](argv)
        args.backbone = name
        return args

    def source_hashes():
        hashes = saved["source_hashes"]()
        for path in sorted((core.ROOT / "fabotron/baselines").glob("*.py")):
            hashes[str(path.relative_to(core.ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return hashes

    def write_json(path, data):
        architecture = data.get("config", {}).get("architecture") if isinstance(data, dict) else None
        if architecture is not None:
            architecture["backbone"] = DESCRIPTIONS[name]
        saved["write_json"](path, data)

    core.Fabotron, core.WINDOW = build, temporal_window(name)
    core.parse_args, core.source_hashes, core.write_json = parse_args, source_hashes, write_json
    try:
        yield
    finally:
        for key, value in saved.items():
            setattr(core, key, value)


def main(argv=None):
    name, rest = split_backbone(sys.argv[1:] if argv is None else list(argv))
    with baseline_training(name):
        return core.main(rest)


if __name__ == "__main__":
    main()
