# ==================== train_4_parallel.py ====================
import os
import sys
import traceback
import numpy as np
import torch
from multiprocessing import Process

TOTAL_STEPS = 1_900_000
ROLLOUT_STEPS = 2048
SEED = 0
MODES = ["nominal", "reward", "filter", "dual"]

script_dir = os.path.dirname(os.path.abspath(__file__))
base = os.path.dirname(script_dir)
log_dir = os.path.join(script_dir, "logs")
os.makedirs(log_dir, exist_ok=True)

folders = {
    "nominal": os.path.join(base, "ppo_pendulum_cbf_nominal"),
    "reward":  os.path.join(base, "ppo_pendulum_cbf_reward"),
    "filter":  os.path.join(base, "ppo_pendulum_cbf_filter"),
    "dual":    os.path.join(base, "ppo_pendulum_cbf_dual"),
}

def train_one(mode):
    try:
        torch.set_num_threads(1)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        folder = folders[mode]
        if folder not in sys.path:
            sys.path.insert(0, folder)

        for mod_name in list(sys.modules.keys()):
            if mod_name in ("agent", "pendulum_sim", "models", "helper"):
                del sys.modules[mod_name]

        from agent import Agent
        from pendulum_sim import Pendulum

        agent = Agent(state_dim=4, action_dim=1)
        sim = Pendulum(mode=mode)

        rewards_log, collisions_log, steps_log = [], [], []
        total_steps, ep, episode_reward = 0, 0, 0.0
        collided_ep = False
        state = sim.reset()

        while total_steps < TOTAL_STEPS:
            states, actions, log_probs = [], [], []
            rewards, dones, values = [], [], []

            for _ in range(ROLLOUT_STEPS):
                action, log_prob = agent.select_action(state)
                next_state, reward, done, info = sim.step(action)

                states.append(state)
                actions.append(action)
                log_probs.append(log_prob)
                rewards.append(reward)
                dones.append(float(done))

                with torch.no_grad():
                    value = agent.critic(torch.FloatTensor(state).unsqueeze(0)).item()
                values.append(value)

                state = next_state
                episode_reward += reward
                total_steps += 1
                if info.get("collided", False):
                    collided_ep = True

                if done:
                    ep += 1
                    rewards_log.append(episode_reward)
                    collisions_log.append(1 if collided_ep else 0)
                    steps_log.append(total_steps)
                    if ep % 50 == 0:
                        print(f"{mode:8s} | Ep {ep:5d} | R {np.mean(rewards_log[-50:]):8.1f} "
                              f"| coll {np.mean(collisions_log[-50:]):.2f} | steps {total_steps}", flush=True)
                    episode_reward = 0.0
                    collided_ep = False
                    state = sim.reset()

                if total_steps >= TOTAL_STEPS:
                    break

            if len(rewards) == 0:
                break

            with torch.no_grad():
                next_value = 0.0 if done else agent.critic(torch.FloatTensor(state).unsqueeze(0)).item()
            adv, ret = agent.compute_gae(rewards, values, dones, next_value)
            agent.update(states, actions, log_probs, adv, ret)

        np.savez(os.path.join(log_dir, f"{mode}.npz"),
                 rewards=np.array(rewards_log),
                 collisions=np.array(collisions_log),
                 steps=np.array(steps_log))
        torch.save(agent.actor.state_dict(), os.path.join(log_dir, f"actor_{mode}.pth"))
        torch.save(agent.critic.state_dict(), os.path.join(log_dir, f"critic_{mode}.pth"))
        print(f"{mode} finished.", flush=True)

    except Exception:
        print(f"!!! {mode} CRASHED:\n{traceback.format_exc()}", flush=True)

if __name__ == "__main__":
    procs = [Process(target=train_one, args=(m,)) for m in MODES]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print("\nAll four modes finished.")