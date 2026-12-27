"""Ways to reuse the teacher inside the unmodified public ASTEROID protocol (extends orig_latent.py).

The teacher is the action head trained on the true goal (results/truez/..., made by orig_latent.py --oracle 1).
  --arm frozen   A: teacher head frozen, point estimate of the goal, only the estimator learns
  --arm fm       B: teacher head frozen, flow-matching estimator, one sample per episode (never an average)
  --arm tune     C: head starts from the teacher and is fine-tuned on the student's own estimate
  --arm res      A + residual head that also reads the history (zero at start), trained by imitation
  --arm fmres    B + the same residual head
Environments, data collection, trunk, optimiser, epochs and evaluation are the original ones.
"""
import argparse, os, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, tqdm
from experiments.config import parse_with_config
from experiments.train_asteroid import get_loss_mask, get_optimizer_scheduler, data_step
from experiments.eval_policy import evaluate_policy_on_envs
from environments.create_envs import create_env
from environments.rollout_policy import TransformerPolicy, ContextAccumulationPolicy, get_rollout_policy
from datasets.collect_data import merge_sequence_datasets
from models.model import device
from orig_latent import LatentDT, TruePolicy, batches

STEPS = 8


class Reuse(LatentDT):
    def __init__(self, config, scale, arm, H):
        super().__init__(config, scale)
        w, sd = self.n_embd, self.state_dim
        self.arm, self.H, self.hold = arm, H, None
        self.is_fm, self.has_res = arm in ("fm", "fmres"), arm in ("res", "fmres")
        if self.is_fm:
            self.flow = nn.Sequential(nn.Linear(w + sd + 1, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, sd))
        if self.has_res:
            self.res = nn.Sequential(nn.Linear(w + 2 * sd, w), nn.ReLU(), nn.Linear(w, self.action_dim))
            nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)

    def sample(self, h):
        z = torch.randn(*h.shape[:-1], self.state_dim, device=h.device)
        for k in range(STEPS):
            tau = torch.full((*h.shape[:-1], 1), k / STEPS, device=h.device)
            z = z + self.flow(torch.cat([h, z, tau], -1)) / STEPS
        return z

    def act(self, s, h, code):
        logits = self.pi(torch.cat([s * self.scale, code], -1))
        return logits + self.res(torch.cat([h.detach(), s * self.scale, code], -1)) if self.has_res else logits  # the trunk learns only from the goal loss

    def forward(self, x):
        s = x["states"]
        shift = lambda v: torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], 1)
        h = self.hidden(s, shift(x["actions"]), shift(x["rewards"]), shift(x["dones"]))
        goal = x["goal"][:, None].expand(-1, s.shape[1], -1) * self.scale
        if self.is_fm:
            noise, tau = torch.randn_like(goal), torch.rand(*goal.shape[:-1], 1, device=goal.device)
            v = self.flow(torch.cat([h, (1 - tau) * noise + tau * goal, tau], -1))
            aux = ((v - (goal - noise)) ** 2).sum(-1)
            with torch.no_grad():  # the sample drawn at the first step of each episode is held for that episode
                start = (torch.arange(s.shape[1], device=s.device) // self.H) * self.H
                code = self.sample(h.detach())[:, start]
        else:
            z = self.goal_head(h)
            aux, code = ((z - goal) ** 2).sum(-1), z.detach()
        return self.act(s, h, code), aux, ((code - goal) ** 2).sum(-1)

    def get_action(self, cur, s, a, r, d):
        n = cur.shape[0]
        seen = 0 if s is None else s.shape[1]
        if s is None:
            s, a, r, d = cur[:, None], torch.zeros(n, 1, self.action_dim, device=device), torch.zeros(n, 1, device=device), torch.zeros(n, 1, device=device)
        else:
            s = torch.cat([s, cur[:, None]], 1)
            a = torch.cat([torch.zeros(n, 1, self.action_dim, device=device), a], 1)
            r, d = torch.cat([torch.zeros(n, 1, device=device), r], 1), torch.cat([torch.zeros(n, 1, device=device), d], 1)
            s, a, r, d = s[:, -self.horizon:], a[:, -self.horizon:], r[:, -self.horizon:], d[:, -self.horizon:]
        h = self.hidden(s, a, r, d)[:, -1]
        if self.true is not None:
            code = self.true
        elif self.is_fm:
            if seen % self.H == 0 or self.hold is None or self.hold.shape[0] != n:
                self.hold = self.sample(h)
            code = self.hold
        else:
            code = self.goal_head(h)
        return self.act(cur, h, code)


def losses(model, batch, H):
    batch = {k: v.to(device) for k, v in batch.items()}
    logits, aux, err = model(batch)
    valid = batch["attention_mask"]; last = get_loss_mask(valid, H)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["expert_actions"].reshape(-1, logits.shape[-1]), reduction="none").reshape(valid.shape)
    return (ce * last).sum() / last.sum(), (aux * valid).sum() / valid.sum(), ((err * last).sum() / last.sum()).sqrt()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_name", type=str, default="darkroom-easy"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset_size", type=int, default=10000); p.add_argument("--dagger_steps", type=int, default=3)
    p.add_argument("--n_envs", type=int, default=10000); p.add_argument("--eval_episodes", type=int, default=40)
    p.add_argument("--num_layers", type=int, default=4); p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1); p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--warmup_ratio", type=float, default=0.03); p.add_argument("--arm", type=str, required=True, choices=["frozen", "fm", "tune", "res", "fmres"])
    p.add_argument("--save_dir", type=str, default="results"); p.add_argument("--teacher_dir", type=str, default="results/truez")
    args = parse_with_config(p)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    out = os.path.join(args.save_dir, args.arm, f"{args.arm}-{args.env_name}-seed{args.seed}"); os.makedirs(out, exist_ok=True)
    train_envs, test_envs, eval_envs = create_env(args.env_name, args.dataset_size, args.n_envs)
    one = train_envs[0]._envs[0]; H = one.horizon
    scale = 1.0 if "navigation" in args.env_name else 1.0 / one.dim
    model = Reuse({"horizon": H * args.dagger_steps, "state_dim": one.state_dim, "action_dim": one.action_dim, "n_layer": args.num_layers,
                   "n_head": args.num_heads, "n_embd": 128, "dropout": args.dropout, "shuffle": True, "test": False,
                   "continuous_action": False, "gmm_heads": 1}, scale, args.arm, H).to(device)
    teacher = torch.load(f"{args.teacher_dir}/truez-{args.env_name}-seed{args.seed}/final_model.pth", map_location=device)
    model.pi.load_state_dict({k[3:]: v for k, v in teacher.items() if k.startswith("pi.")})
    if args.arm != "tune":
        for q in model.pi.parameters(): q.requires_grad_(False)
    imitate = args.arm in ("tune", "res", "fmres")
    print("arm", args.arm, "scale", scale, "trainable", sum(q.numel() for q in model.parameters() if q.requires_grad), flush=True)
    train, test = data_step(out, 0, train_envs, test_envs, get_rollout_policy("expert"), H)
    cur = H
    for step in range(args.dagger_steps):
        opt, sched = get_optimizer_scheduler(model, len(train) // args.batch_size * args.num_epochs, args.lr, args.warmup_ratio)
        loader = batches(train, args.batch_size, True)
        for epoch in tqdm.tqdm(range(args.num_epochs), desc=f"step {step}", mininterval=120):
            model.train()
            for batch in loader:
                ce, aux, _ = losses(model, batch, H)
                opt.zero_grad(); (ce + aux if imitate else aux).backward(); opt.step(); sched.step()
        model.eval(); model.true = None; model.hold = None
        with torch.no_grad():
            stat = np.mean([[v.item() for v in losses(model, b, H)] for b in batches(test, args.batch_size, False)], 0)
        print(f"step {step} train-tail ce {ce.item():.4f} aux {aux.item():.5f} | held-out ce {stat[0]:.4f} aux {stat[1]:.5f} last-episode goal rmse {stat[2]:.4f}", flush=True)
        ev = lambda pol, name: evaluate_policy_on_envs(eval_envs=eval_envs, policy=pol, eval_horizon=args.eval_episodes * H, env_horizon=H,
                                                       save_dir=os.path.join(out, f"dagger_step_{step}", name), env_name=args.env_name, plot=False)
        model.hold = None
        r = ev(TransformerPolicy(model, 1.0, cur, H, False, False), "eval")
        print(f"step {step} est-z last {r['mean_returns'][-1]:.3f} sum {np.sum(r['mean_returns']):.3f}", flush=True)
        if step == args.dagger_steps - 1:
            r = ev(TruePolicy(model, 1.0, cur, H, False, False), "eval_true"); model.true = None
            print(f"step {step} true-z last {r['mean_returns'][-1]:.3f} sum {np.sum(r['mean_returns']):.3f}", flush=True)
        else:
            cur = H * (step + 2); model.hold = None
            a, b = data_step(out, step + 1, train_envs, test_envs, ContextAccumulationPolicy(model, 1.0, cur, H, False, 0.0), cur)
            train, test = merge_sequence_datasets(train, a), merge_sequence_datasets(test, b)
    torch.save(model.state_dict(), os.path.join(out, "final_model.pth"))
