"""Train dual-timescale (B3) and structural-ablation DRL policies with zero-retraining cross-year evaluation."""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import src.compat  # noqa: F401
from evaluate_frozen import ALGORITHMS, evaluate_run, score_episode, write_ledger
from src import config_protocol as C
from src.datasets import file_sha256, fit_scaler, load_scaler, make_features, save_scaler, scaler_sha256
from src.environments.env_unified import make_env
from src.models.extractors import get_extractor


def linear_schedule(initial_lr: float):
    def schedule(progress_remaining: float) -> float:
        return max(float(progress_remaining), 0.0) * float(initial_lr)
    return schedule


def hyperparameters(algo: str) -> dict:
    return dict({"dqn": C.DQN_KW, "ddqn": C.DQN_KW, "ft": C.FT_KW, "ppo": C.PPO_KW, "sac": C.SAC_KW}[algo])


def make_training_vec(env, seed: int) -> VecNormalize:
    vec = DummyVecEnv([lambda: env])
    vec.seed(seed)
    norm_vec = VecNormalize(vec, **C.VECNORM_KW)
    if norm_vec.gamma != C.GAMMA or norm_vec.norm_obs or not norm_vec.norm_reward:
        raise RuntimeError("Invalid VecNormalize configuration")
    return norm_vec


def build_policy_kwargs(market: str, group: str, algo: str) -> dict:
    kwargs = dict(features_extractor_class=get_extractor(market, group), activation_fn=nn.LeakyReLU)
    if algo in ("dqn", "ddqn", "ft"):
        kwargs["net_arch"] = list(C.HEAD_ARCH)
    elif algo == "ppo":
        kwargs.update(net_arch=[dict(pi=[256, 256], vf=[256, 256])], ortho_init=True)
    elif algo == "sac":
        kwargs.update(net_arch=[256, 256], share_features_extractor=False)
    return kwargs


def build_model(market: str, group: str, algo: str, seed: int, vec, device: str = "cpu", parent_dir=None):
    hp = hyperparameters(algo)
    if algo != "sac":
        hp["learning_rate"] = linear_schedule(hp["learning_rate"])
    if algo == "ft":
        if parent_dir is None:
            raise ValueError("Chained fine-tuning (--algo ft) requires --parent-dir pointing to the frozen base/parent run")
        model = DQN.load(str(Path(parent_dir) / "selected.zip"), env=vec, device=device, **hp)
        model._n_updates = 0
        model.num_timesteps = 0
        model._n_calls = 0
        if model.replay_buffer.size() != 0:
            raise RuntimeError("Fine-tuning replay buffer must start empty")
        model.set_random_seed(int(seed))
        return model
    return ALGORITHMS[algo](
        "MlpPolicy", vec,
        policy_kwargs=build_policy_kwargs(market, group, algo),
        seed=int(seed), device=device, verbose=0, **hp,
    )


def _policy_weight_digest(model) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.policy.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class ValidationCheckpointCallback(BaseCallback):
    """Select checkpoints strictly via unshaped economic return on source-year H_val = [5088, 6552)."""

    def __init__(self, market, source_year, group, algo, run_dir, scaler, features, eval_freq, total_steps, data_root=None):
        super().__init__()
        self.market = market
        self.source_year = int(source_year)
        self.group = group
        self.algo = algo
        self.run_dir = Path(run_dir)
        self.scaler = scaler
        self.features = features
        self.eval_freq = int(eval_freq)
        self.total_steps = int(total_steps)
        self.data_root = data_root
        self.candidates = []
        self.best_score = -float("inf")
        self.best_index = None
        self.best_438k = None
        self.best_876k = None

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq or self.num_timesteps > self.total_steps:
            return True
        for param in self.model.policy.parameters():
            if not bool(torch.isfinite(param).all()):
                raise FloatingPointError("Non-finite policy parameter encountered")
        summary, ledger = score_episode(
            self.model, self.market, self.source_year, self.group, self.scaler,
            C.TRAIN_END, C.VAL_END, continuous_action=(self.algo == "sac"),
            data_root=self.data_root, features=self.features,
        )
        idx = len(self.candidates) + 1
        rel_ledger = f"ledgers/val_candidate_{idx:03d}.csv.gz"
        write_ledger(self.run_dir / rel_ledger, ledger)
        # Matches production train_worker.py: ckpt50.zip holds the latest evaluated candidate
        # (candidate #50 at 438k for DQN/DDQN/SAC, candidate #10/#20 for FT-10%/20%, candidate #100 at 876k for PPO).
        self.model.save(str(self.run_dir / "ckpt50.zip"))
        record = dict(
            index=idx,
            trigger_step=int(self.num_timesteps),
            n_updates=int(self.model._n_updates),
            score=summary["score"],
            val_score=summary["score"],
            ledger_path=rel_ledger,
            policy_state_sha256=_policy_weight_digest(self.model),
            weight_sha256=file_sha256(self.run_dir / "ckpt50.zip"),
        )
        if summary["score"] > self.best_score:
            self.best_score = summary["score"]
            self.best_index = idx
            shutil.copyfile(str(self.run_dir / "ckpt50.zip"), str(self.run_dir / "selected.zip"))
        if self.algo == "ppo":
            if self.num_timesteps <= C.FULL_STEPS and (self.best_438k is None or summary["score"] > self.best_438k["score"]):
                self.best_438k = dict(record)
                shutil.copyfile(str(self.run_dir / "ckpt50.zip"), str(self.run_dir / "selected_438k.zip"))
            if self.total_steps >= C.PPO_STEPS and self.num_timesteps <= C.PPO_STEPS and (self.best_876k is None or summary["score"] > self.best_876k["score"]):
                self.best_876k = dict(record)
                shutil.copyfile(str(self.run_dir / "ckpt50.zip"), str(self.run_dir / "selected_876k.zip"))
        self.candidates.append(record)
        (self.run_dir / "candidates.json").write_text(json.dumps(self.candidates, indent=2), encoding="utf-8")
        print(f"[val candidate {idx:02d} @ step {self.num_timesteps}] val_return={summary['score']:.2f}", flush=True)
        return True


def train_and_evaluate(
    market: str, source_year: int, algo: str, group: str, seed: int,
    run_dir: Path, steps: int = None, eval_freq: int = None,
    device: str = "cpu", data_root=None, parent_dir: Path = None,
    targets=None,
) -> dict:
    market = str(market).upper()
    algo = str(algo).lower()
    full_group = C.normalize_group(market, group)
    short_group = full_group.split("-", 1)[1]
    source_year = int(source_year)
    seed = int(seed)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

    if steps is None:
        steps = C.FT10_STEPS if algo == "ft" else (C.PPO_STEPS if algo == "ppo" else C.FULL_STEPS)
    if eval_freq is None:
        eval_freq = C.FT_EVAL_FREQ if algo == "ft" else C.EVAL_FREQ
    if steps // eval_freq < 1:
        raise ValueError(f"--steps ({steps}) must be at least --eval-freq ({eval_freq})")

    if algo == "ft":
        if parent_dir is None:
            raise ValueError("--algo ft requires --parent-dir")
        scaler = load_scaler(Path(parent_dir) / "scaler.json")
    else:
        scaler = fit_scaler(market, source_year, data_root=data_root)
    save_scaler(scaler, run_dir / "scaler.json")
    frozen_hash = scaler_sha256(scaler)

    features = make_features(market, source_year, scaler, data_root=data_root)
    env = make_env(
        market, source_year, group=full_group, scaler=scaler,
        training=True, start=0, end=C.TRAIN_END,
        continuous_action=(algo == "sac"), data_root=data_root,
        features=features, seed=seed,
    )
    vec = make_training_vec(env, seed)
    model = build_model(market, full_group, algo, seed, vec, device=device, parent_dir=parent_dir)

    param_counts = dict(
        total_parameters=sum(p.numel() for p in model.policy.parameters()),
        trainable_parameters=sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
    )
    (run_dir / "model_summary.json").write_text(json.dumps(param_counts, indent=2), encoding="utf-8")

    callback = ValidationCheckpointCallback(
        market, source_year, full_group, algo, run_dir, scaler, features, eval_freq, steps, data_root
    )
    t0 = time.perf_counter()
    try:
        model.learn(total_timesteps=int(steps), callback=callback, reset_num_timesteps=True)
        train_sec = time.perf_counter() - t0
        if scaler_sha256(scaler) != frozen_hash:
            raise RuntimeError("Frozen observation scaler was mutated during training")
        vec.save(str(run_dir / "reward_normalizer.pkl"))

        tags = ["selected", "ckpt50"]
        if algo == "ppo":
            if (run_dir / "selected_438k.zip").is_file():
                tags.append("selected_438k")
            if steps >= C.PPO_STEPS and (run_dir / "selected_876k.zip").is_file():
                tags.append("selected_876k")

        eval_targets = list(targets) if targets is not None else (
            [source_year + 1] if algo == "ft" and (source_year + 1) in C.YEARS[market] else list(C.YEARS[market])
        )
        meta = dict(
            market=market,
            source_year=source_year,
            algo=algo,
            group=short_group,
            full_group=full_group,
            seed=seed,
            requested_steps=int(steps),
            env_steps=int(model.num_timesteps),
            actual_env_steps=int(model.num_timesteps),
            grad_updates=int(model._n_updates),
            n_candidates=len(callback.candidates),
            selected_index=callback.best_index,
            selected_score=callback.best_score,
            selected_val_score=callback.best_score,
            selected_438k=callback.best_438k,
            selected_876k=callback.best_876k,
            checkpoint_tags=tags,
            fit_start=0,
            fit_end=C.TRAIN_END,
            scaler_sha256=frozen_hash,
            scaler_source_year=int(scaler["source_year"]),
            wall_clock_train_sec=train_sec,
            targets=eval_targets,
            model_parameters=param_counts,
        )
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        evaluate_run(
            run_dir, targets=eval_targets, device=device, data_root=data_root,
            save_ledgers=True, output_dir=run_dir,
        )
        return meta
    finally:
        vec.close()
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["DE", "AB"], required=True)
    parser.add_argument("--source-year", type=int, required=True)
    parser.add_argument("--algo", choices=["dqn", "ddqn", "ppo", "sac", "ft"], default="dqn")
    parser.add_argument("--group", default="B3", help="B3 | B0 | B0-L | FLAT-P | MM-P | B3-Z")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, help="Training timesteps (default: 438000 for DQN/DDQN/SAC; 876000 for PPO; 43800 for FT-10%%)")
    parser.add_argument("--eval-freq", type=int, help="Validation checkpoint interval (default: 8760; 4380 for FT)")
    parser.add_argument("--parent-dir", type=Path, help="Parent run directory (required when --algo ft)")
    parser.add_argument("--targets", type=int, nargs="*", help="Optional subset of target evaluation years")
    parser.add_argument("--run-dir", type=Path, required=True, help="Output directory for checkpoints & ledgers")
    parser.add_argument("--data-root", type=Path, help="Dataset root directory (default: ./data or $BESS_DATA_ROOT)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    meta = train_and_evaluate(
        market=args.market,
        source_year=args.source_year,
        algo=args.algo,
        group=args.group,
        seed=args.seed,
        run_dir=args.run_dir,
        steps=args.steps,
        eval_freq=args.eval_freq,
        device=args.device,
        data_root=args.data_root,
        parent_dir=args.parent_dir,
        targets=args.targets,
    )
    print(
        f"Completed {meta['market']} {meta['algo'].upper()} ({meta['group']}) seed={meta['seed']}: "
        f"selected candidate #{meta['selected_index']} (val_return={meta['selected_val_score']:.2f})"
    )


if __name__ == "__main__":
    main()
