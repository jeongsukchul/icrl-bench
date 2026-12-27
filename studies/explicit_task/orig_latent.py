"""Latent arm inside the unmodified public ASTEROID code (WEIRDLabUW/asteroid @95eee5e).

Same environments, data collection, Transformer trunk, optimizer, epochs and evaluation as experiments/train_asteroid.py.
The only change is the student: the trunk reads the history and predicts the hidden goal (MSE at every valid token),
and the action head reads only the current state and that prediction (stop-gradient), not the history.
At the end the same checkpoint is also evaluated with the true goal in place of the prediction.
Run with PYTHONPATH pointing at the cloned original code.
"""
import argparse, os, pickle, random, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, tqdm
from experiments.config import parse_with_config
from experiments.train_asteroid import get_loss_mask, get_optimizer_scheduler, data_step
from experiments.eval_policy import evaluate_policy_on_envs
from environments.create_envs import create_env
from environments.rollout_policy import TransformerPolicy, ContextAccumulationPolicy, get_rollout_policy
from datasets.collect_data import merge_sequence_datasets
from datasets.dataset import collate_fn
from models import DecisionTransformer
from models.model import device


class LatentDT(DecisionTransformer):
    def __init__(self, config, scale):
        super().__init__(config)
        w = self.n_embd
        self.scale, self.true, self.oracle = scale, None, False
        self.goal_head = nn.Linear(w, self.state_dim)
        self.pi = nn.Sequential(nn.Linear(2 * self.state_dim, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, self.action_dim))

    def hidden(self, s, a, r, d):
        x = self.embed_ln(self.embed_transition(torch.cat([s, a, r.unsqueeze(-1), d.unsqueeze(-1)], 2)))
        return self.transformer(inputs_embeds=x)["last_hidden_state"]

    def forward(self, x):
        s, n = x["states"], x["states"].shape[0]
        shift = lambda v: torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], 1)
        z = self.goal_head(self.hidden(s, shift(x["actions"]), shift(x["rewards"]), shift(x["dones"])))
        code = x["goal"][:, None].expand_as(z) * self.scale if self.oracle else z.detach()
        return self.pi(torch.cat([s * self.scale, code], -1)), z

    def get_action(self, cur, s, a, r, d):
        n = cur.shape[0]
        if s is None:
            s, a, r, d = cur[:, None], torch.zeros(n, 1, self.action_dim, device=device), torch.zeros(n, 1, device=device), torch.zeros(n, 1, device=device)
        else:
            s = torch.cat([s, cur[:, None]], 1)
            a = torch.cat([torch.zeros(n, 1, self.action_dim, device=device), a], 1)
            r, d = torch.cat([torch.zeros(n, 1, device=device), r], 1), torch.cat([torch.zeros(n, 1, device=device), d], 1)
            s, a, r, d = s[:, -self.horizon:], a[:, -self.horizon:], r[:, -self.horizon:], d[:, -self.horizon:]
        z = self.goal_head(self.hidden(s, a, r, d)[:, -1]) if self.true is None else self.true
        return self.pi(torch.cat([cur * self.scale, z], -1))


class TruePolicy(TransformerPolicy):
    """Evaluation control: the action head receives the true goal."""
    def set_env(self, env):
        super().set_env(env)
        self.model.true = torch.tensor(np.stack([e.goal for e in env._envs]), dtype=torch.float32, device=device) * self.model.scale


class TrueCollect(ContextAccumulationPolicy):
    """Collection for the true-goal student: the action head receives the true goal."""
    def set_env(self, env):
        super().set_env(env)
        self.model.true = torch.tensor(np.stack([e.goal for e in env._envs]), dtype=torch.float32, device=device) * self.model.scale


def batches(dataset, size, shuffle):
    def collate(items):
        out = collate_fn([{k: torch.as_tensor(np.asarray(t[k]), dtype=torch.float32) for k in ("states", "actions", "expert_actions", "rewards", "dones")} for t in items])
        out["goal"] = torch.as_tensor(np.stack([t["goal"] for t in items]), dtype=torch.float32)
        return out
    return torch.utils.data.DataLoader(dataset.trajs, batch_size=size, shuffle=shuffle, collate_fn=collate)


def losses(model, batch, env_horizon):
    batch = {k: v.to(device) for k, v in batch.items()}
    logits, z = model(batch)
    valid = batch["attention_mask"]
    last = get_loss_mask(valid, env_horizon)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["expert_actions"].reshape(-1, logits.shape[-1]), reduction="none").reshape(valid.shape)
    err = ((z - batch["goal"][:, None] * model.scale) ** 2).sum(-1)
    return (ce * last).sum() / last.sum(), (err * valid).sum() / valid.sum(), ((err * last).sum() / last.sum()).sqrt()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_name", type=str, default="darkroom-easy"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset_size", type=int, default=10000); p.add_argument("--dagger_steps", type=int, default=3)
    p.add_argument("--n_envs", type=int, default=10000); p.add_argument("--eval_episodes", type=int, default=40)
    p.add_argument("--num_layers", type=int, default=4); p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1); p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--warmup_ratio", type=float, default=0.03); p.add_argument("--oracle", type=int, default=0); p.add_argument("--frozen", type=int, default=0); p.add_argument("--save_dir", type=str, default="results/pointz")
    args = parse_with_config(p)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    name = "truez" if args.oracle else "frozen" if args.frozen else "pointz"
    out = os.path.join(args.save_dir.replace("pointz", name), f"{name}-{args.env_name}-seed{args.seed}"); os.makedirs(out, exist_ok=True)
    train_envs, test_envs, eval_envs = create_env(args.env_name, args.dataset_size, args.n_envs)
    one = train_envs[0]._envs[0]
    H = one.horizon
    scale = 1.0 if "navigation" in args.env_name else 1.0 / one.dim
    model = LatentDT({"horizon": H * args.dagger_steps, "state_dim": one.state_dim, "action_dim": one.action_dim, "n_layer": args.num_layers,
                      "n_head": args.num_heads, "n_embd": 128, "dropout": args.dropout, "shuffle": True, "test": False,
                      "continuous_action": False, "gmm_heads": 1}, scale).to(device)
    model.oracle = bool(args.oracle)
    if args.frozen:  # action head copied from the student trained on the true goal, never updated; only the estimator learns
        teacher = torch.load(f"results/truez/truez-{args.env_name}-seed{args.seed}/final_model.pth", map_location=device)
        model.pi.load_state_dict({k[3:]: v for k, v in teacher.items() if k.startswith("pi.")})
        for q in model.pi.parameters(): q.requires_grad_(False)
    print("scale", scale, "parameters", sum(q.numel() for q in model.parameters()), flush=True)
    train, test = data_step(out, 0, train_envs, test_envs, get_rollout_policy("expert"), H)
    cur = H
    for step in range(args.dagger_steps):
        opt, sched = get_optimizer_scheduler(model, len(train) // args.batch_size * args.num_epochs, args.lr, args.warmup_ratio)
        loader = batches(train, args.batch_size, True)
        for epoch in tqdm.tqdm(range(args.num_epochs), desc=f"step {step}", mininterval=60):
            model.train()
            for batch in loader:
                ce, mse, _ = losses(model, batch, H)
                opt.zero_grad(); (mse if args.frozen else ce + mse).backward(); opt.step(); sched.step()
        model.eval(); model.true = None
        with torch.no_grad():
            stat = np.mean([[v.item() for v in losses(model, b, H)] for b in batches(test, args.batch_size, False)], 0)
        print(f"step {step} train-tail ce {ce.item():.4f} mse {mse.item():.5f} | held-out ce {stat[0]:.4f} goal mse {stat[1]:.5f} last-episode goal rmse {stat[2]:.4f}", flush=True)
        ev = lambda pol, name: evaluate_policy_on_envs(eval_envs=eval_envs, policy=pol, eval_horizon=args.eval_episodes * H, env_horizon=H,
                                                       save_dir=os.path.join(out, f"dagger_step_{step}", name), env_name=args.env_name, plot=False)
        r = ev((TruePolicy if args.oracle else TransformerPolicy)(model, 1.0, cur, H, False, False), "eval"); model.true = None
        print(f"step {step} est-z last {r['mean_returns'][-1]:.3f} sum {np.sum(r['mean_returns']):.3f}", flush=True)
        if step == args.dagger_steps - 1 and not args.oracle:
            r = ev(TruePolicy(model, 1.0, cur, H, False, False), "eval_true"); model.true = None
            print(f"step {step} true-z last {r['mean_returns'][-1]:.3f} sum {np.sum(r['mean_returns']):.3f}", flush=True)
        if step < args.dagger_steps - 1:
            cur = H * (step + 2)
            a, b = data_step(out, step + 1, train_envs, test_envs, (TrueCollect if args.oracle else ContextAccumulationPolicy)(model, 1.0, cur, H, False, 0.0), cur); model.true = None
            train, test = merge_sequence_datasets(train, a), merge_sequence_datasets(test, b)
    torch.save(model.state_dict(), os.path.join(out, "final_model.pth"))
