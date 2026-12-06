# ==================== test_cbf.py ====================
import time
import numpy as np
import torch
from train.models import ActorNetwork
from train.cart_pole_sim import CartPole

time.sleep(2)


def get_nominal_state(state):
    """Az 5 bemenetű nominális actor számára kivágja az első 5 állapotváltozót."""
    arr = np.asarray(state, dtype=np.float32).flatten()
    return arr[:5]


def run_cbf_episode(actor, env, max_time=15.0, gui_sleep=0.01, verbose=True):
    state = env.reset_test()
    env.max_time = max_time

    total_reward = 0.0
    last_log = 0.0
    min_dist = float("inf")
    intervention_count = 0
    max_corr = 0.0
    done = False

    if verbose:
        print(
            f"\nBarrier center: {env.barrier_center:+.2f} m | "
            f"half: {env.barrier_half:.2f} m | "
            f"start x: {env.x:+.2f} m | "
            f"CBF: {'ON' if env.use_cbf else 'OFF'}"
        )
        print("  Time |      x | fi (deg) |   fi_dot |  F_nom | F_safe |   Dist")

    while env.time < max_time and not env.stop_training:
        nom_state = get_nominal_state(state)
        state_t = torch.from_numpy(nom_state).unsqueeze(0)

        with torch.no_grad():
            action, _ = actor.get_action(state_t, deterministic=True)
        force_nom = float(np.clip(action.item(), -env.max_force, env.max_force))

        if env.use_cbf:
            force_safe = float(env.cbf_filter(force_nom))
        else:
            force_safe = force_nom

        corr = abs(force_safe - force_nom)
        if corr > 1e-4:
            intervention_count += 1
            max_corr = max(max_corr, corr)

        # Megjegyzés: a CartPole.step() a saját belső cbf_filter hívásával lép egyet;
        # a naplózott force_safe a szűrő által módosított parancs.
        state, reward, done, _ = env.step(force_safe)
        total_reward += reward

        d = env._signed_dist_to_barrier(env.x)
        min_dist = min(min_dist, d)

        env.update_gui()
        if gui_sleep > 0:
            time.sleep(gui_sleep)

        if verbose and (env.time - last_log >= 0.1 or done):
            print(
                f"  {env.time:5.2f} | {env.x:+6.2f} | {np.rad2deg(env.fi):+7.2f} | "
                f"{env.fi_dot:+8.3f} | {force_nom:+6.1f} | {force_safe:+6.1f} | {d:+6.2f}"
            )
            last_log = env.time

        if done:
            break

    survived = (
        (not done)
        or (
            env.time >= max_time - 1e-9
            and abs(env.x) < env.max_x
            and abs(env.err()) <= env.max_angle
            and min_dist >= 0.0
        )
    )

    return {
        "survived": survived,
        "time": env.time,
        "reward": total_reward,
        "min_dist": min_dist,
        "interventions": intervention_count,
        "max_corr": max_corr,
    }


def test_cbf(
    actor_path="actor_ultimate2.pth",
    episodes=10,
    use_cbf=True,
    barrier_move=True,
    alpha=8.0,
    max_time=15.0,
):
    actor = ActorNetwork(state_dim=5, action_dim=1, hidden_size=128)
    actor.load_state_dict(torch.load(actor_path, map_location="cpu"))
    actor.eval()

    env = CartPole()
    env.use_cbf = use_cbf
    env.barrier_move = barrier_move
    env.alpha = alpha
    env.cbf_lambda = 0.0
    env.max_angle = np.deg2rad(180)
    env.max_time = max_time
    env.gui()

    print("=" * 64)
    print(f"TEST CBF | use_cbf={use_cbf} | barrier_move={barrier_move} | alpha={alpha}")
    print("=" * 64)

    results = []
    for ep in range(episodes):
        env.current_episode = ep + 1
        print(f"\n--- Episode {ep + 1}/{episodes} ---")
        res = run_cbf_episode(actor, env, max_time=max_time, gui_sleep=0.01, verbose=True)
        results.append(res)

        status = "SAFE / OK" if res["survived"] else "FAIL / HIT"
        print(
            f"Result: {status} | Time: {res['time']:.2f}s | "
            f"Reward: {res['reward']:.1f} | min_dist: {res['min_dist']:+.3f} m | "
            f"interventions: {res['interventions']} (max ΔF: {res['max_corr']:.1f} N)"
        )

        if env.stop_training:
            break

    safe_runs = sum(1 for r in results if r["survived"])
    worst_min_dist = min(r["min_dist"] for r in results) if results else float("nan")
    total_int = sum(r["interventions"] for r in results)

    print("\n" + "=" * 64)
    print("ÖSSZESÍTÉS")
    print(f"Túlélő / sikeres futások: {safe_runs}/{len(results)}")
    print(f"Legkisebb mért barrier-távolság (min_dist): {worst_min_dist:+.3f} m")
    print(f"Összes beavatkozási lépés: {total_int}")
    print("=" * 64)

    actor.train()


if __name__ == "__main__":
    test_cbf(
        actor_path="actor_ultimate2.pth",
        episodes=10,
        use_cbf=True,
        barrier_move=True,
        alpha=8.0,
        max_time=15.0,
    )