#!/usr/bin/env python3
""" the STEP UNIT of every 'every N updates' setting (CPU, stdlib only; imported by preflight, projection, tests).

Halo/HF counts OPTIMIZER STEPS (trainer.state.global_step): max_steps, save_steps, full_state_every, full_state_at_steps, logging_steps,
sync_weights_every_n_steps, the `update_index` stamp of crater_p1_selfplay (= global_step when the collection starts) and persample `upd-<global_step+1>`.
Our plan counts UPDATES = COLLECTIONS: one collection of fresh rollouts (self-play: 128 moves) trained `num_iterations` times.
TRL rule (trl grpo_trainer.py `_prepare_inputs`): a collection is made every `steps_per_generation * num_iterations` micro-steps; an optimizer step is
`gradient_accumulation_steps` micro-steps. So
    optimizer steps per collection = steps_per_generation * num_iterations / gradient_accumulation_steps   (must be a whole number, >= 1)
Self-play T4/T8: 16 * 2 / 16 = 2 -> 100 updates = max_steps 200.  Question stage T6: 16 * 1 / 16 = 1 -> 100 updates = max_steps 100.
Checkpoints and full states must land on COLLECTION BOUNDARIES (global_step a multiple of steps per collection): a resume re-collects at once."""

LOCKED_UPDATES = 100          # T4, T6, T8: the decided recipe (100 collections)


def steps_per_collection(cfg):
    spg, ni, ga = int(cfg.get("steps_per_generation") or 1), int(cfg.get("num_iterations") or 1), int(cfg.get("gradient_accumulation_steps") or 1)
    if (spg * ni) % ga: raise ValueError(f"steps_per_generation {spg} x num_iterations {ni} is not a multiple of gradient_accumulation_steps {ga}: an optimizer step would straddle two collections")
    return spg * ni // ga


def simulate(max_steps, spg, ni, ga):
    """The HF loop + TRL generation cadence, exactly: micro-steps are drawn until `max_steps` optimizer steps are done.
    Returns dict(collections, optimizer_steps, micro_steps, stamps = global_step at each collection start (the update_index stamps))."""
    micro = global_step = 0; stamps = []
    while global_step < max_steps:
        if micro % (spg * ni) == 0: stamps.append(global_step)          # TRL: generate when _step % generate_every == 0
        micro += 1
        if micro % ga == 0: global_step += 1                            # HF: one optimizer step per gradient_accumulation_steps micro-batches
    return dict(collections=len(stamps), optimizer_steps=global_step, micro_steps=micro, stamps=stamps)


def updates_of(cfg, steps=None):
    """Collections that `steps` optimizer steps (default max_steps) amount to."""
    return int(cfg["max_steps"] if steps is None else steps) / steps_per_collection(cfg)


def check_rl(cfg, stage, updates=LOCKED_UPDATES):
    """-> list of problems (empty = ok) for an RL stage config dict (T4/T6/T8)."""
    bad = []
    try: k = steps_per_collection(cfg)
    except ValueError as e: return [f"{stage}: {e}"]
    selfplay = cfg.get("environment_type") in ("crater_p1_selfplay", "crater_p1_hp")
    if selfplay and int(cfg.get("num_iterations") or 1) != 2: bad.append(f"{stage}: self-play recipe is num_iterations 2 (got {cfg.get('num_iterations')})")
    if not selfplay and (int(cfg.get("num_iterations") or 1) != 1 or k != 1): bad.append(f"{stage}: question stage must be 1 optimizer step per update (num_iterations 1, steps_per_generation == gradient_accumulation_steps)")
    ms = cfg.get("max_steps")
    if ms != updates * k: bad.append(f"{stage}: max_steps {ms} != {updates} updates x {k} optimizer steps per collection = {updates * k}")
    if cfg.get("max_steps") is not None and cfg.get("max_steps") % k: bad.append(f"{stage}: max_steps not a multiple of {k}")
    for key in ("save_steps", "full_state_every"):
        v = cfg.get(key)
        if v is not None and int(v) % k: bad.append(f"{stage}: {key} {v} is mid-collection (not a multiple of {k}); a resume would re-collect")
    for s in cfg.get("full_state_at_steps") or []:
        if int(s) % k: bad.append(f"{stage}: full_state_at_steps {s} is mid-collection (not a multiple of {k})")
    if (cfg.get("full_state_at_steps") or [None])[-1:] != [ms] and cfg.get("full_state_at_steps"): bad.append(f"{stage}: full_state_at_steps {cfg.get('full_state_at_steps')} must end at max_steps {ms}")
    if cfg.get("log_phase_times") is not True: bad.append(f"{stage}: log_phase_times must be true (the profiling rows read phase_time/*)")
    return bad
