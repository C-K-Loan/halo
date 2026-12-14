#!/usr/bin/env python3
""" dump the config AS HALO RESOLVES IT (every dataclass default included) -> JSON.  Needs the trainer env (Halo + torch + trl importable); run it with the trainer's python
and the trainer's CUDA_VISIBLE_DEVICES (TrainingArguments checks bf16 against the device).
    resolved_config.py sft|rl CONFIG.yaml OUT.json [--halo DIR]
Same parser calls as the entry scripts (scripts/training/sft.py main(): SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments; scripts/training/grpo/environmental.py main():
EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments, ParallelismArguments), via HaloArgumentParser.load_values + parse_dict (no process group,
no model, no data). On ANY failure OUT.json still gets {"error": ..., "yaml_values": <the yaml as loaded>} so the audit shows the gap instead of a missing file. Exit 0 always unless --strict."""
import dataclasses, json, os, sys

KINDS = {
    "sft": [("halo.configs.sft", "SFTScriptArguments"), ("trl", "SFTConfig"), ("halo.configs.script_arguments", "ModelArguments"), ("halo.configs.parallelism_arguments", "ParallelismArguments")],
    "rl": [("halo.configs.grpo_environmental", "EnvironmentalGRPOScriptArguments"), ("halo.configs.grpo_environmental", "EnvironmentConfig"), ("halo.configs.grpo_environmental", "AsyncRolloutConfig"),
           ("trl", "GRPOConfig"), ("halo.configs.script_arguments", "ModelArguments"), ("halo.configs.parallelism_arguments", "ParallelismArguments")],
}


def jsonable(x):
    if dataclasses.is_dataclass(x) and not isinstance(x, type): return {f.name: jsonable(getattr(x, f.name, None)) for f in dataclasses.fields(x)}
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)): return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None: return x
    return str(x)


def flatten(objs):
    """{ClassName: {field: value}} per dataclass instance; a TrainingArguments subclass's non-init derived fields (device...) are skipped by str-fallback only."""
    return {type(o).__name__: jsonable(o) for o in objs}


def resolve(types, config, load_values=None):
    """types = dataclass classes; returns {ClassName: {...}}. Split out so the CPU test can run it with local dataclasses and no Halo."""
    if load_values is None:
        from halo.configs.parser import HaloArgumentParser
        parser = HaloArgumentParser(types); values = parser.load_values([os.path.abspath(config)])
        out = parser.parse_dict(values)
    else:
        out = load_values(types, config)
    return flatten(out)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv); strict = "--strict" in argv; argv = [x for x in argv if x != "--strict"]
    halo = None
    if "--halo" in argv: i = argv.index("--halo"); halo = argv[i + 1]; del argv[i:i + 2]
    kind, config, out = argv
    rec = {"kind": kind, "config": os.path.abspath(config)}
    try:
        if halo: sys.path.insert(0, halo)
        import importlib
        types = [getattr(importlib.import_module(m), n) for m, n in KINDS[kind]]
        rec["resolved"] = resolve(types, config); rec["note"] = "defaults included (HaloArgumentParser.load_values + parse_dict, same as the entry script)"
    except BaseException as e:      # ImportError (no Halo env), validation errors, SystemExit from argparse
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        try:
            import yaml; rec["yaml_values"] = yaml.safe_load(open(config))
        except Exception as e2: rec["yaml_values_error"] = f"{type(e2).__name__}"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"; json.dump(rec, open(tmp, "w"), indent=1, default=str); os.replace(tmp, out)
    print(("resolved_config ERROR: " + rec["error"]) if "error" in rec else f"resolved_config ok: {sum(len(v) for v in rec['resolved'].values())} fields")
    return 1 if (strict and "error" in rec) else 0


if __name__ == "__main__": sys.exit(main())
