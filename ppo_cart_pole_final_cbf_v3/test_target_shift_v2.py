# ==================== test_target_shift.py ====================
import time
import numpy as np
import torch
from train.models import ActorNetwork
from train.cart_pole_sim import CartPole


def build_nominal_state(env, target_x):
    """
    Az actor_ultimate2.pth 5 bemenetet vár: [x_norm, v_norm, sin_e, cos_e, w].
    A relatív pozíció (env.x - target_x) révén húzza a kocsit a target_x felé.
    """
    x_rel_norm = (env.x - target_x) / env.max_x
    v_norm = env.x_dot / 2.0
    e = env.err()
    sin_e = np.sin(e)
    cos_e = np.cos(e)
    w = env.fi_dot / 5.0
    return np.array([x_rel_norm, v_norm, sin_e, cos_e, w], dtype=np.float32)


def sample_patrol_bounds(env, random_range=True, default_bounds=(-1.0, 1.0), span=1.0):
    """
    Ha random_range=True:
      - a járőrözési sáv középpontja (center) véletlenszerűen [-1.0, +1.0] között van,
      - a sáv [center - span, center + span] (pl. center=-0.9, span=1.0 -> [-1.9, +0.1]),
      - a pályahatárba (env.max_x) és a barrier_half-ba igazítva, hogy ne lógjon ki.
    Ha random_range=False:
      - a default_bounds (pl. (-1.0, 1.0)) tartományt használja.
    """
    max_center_allowed = max(0.2, env.max_x - env.barrier_half - span - 0.25)

    if not random_range:
        p_min, p_max = default_bounds
        p_min = float(np.clip(p_min, -env.max_x + env.barrier_half + 0.2, env.max_x - env.barrier_half - 0.5))
        p_max = float(np.clip(p_max, p_min + 0.5, env.max_x - env.barrier_half - 0.2))
        return p_min, p_max

    center = float(np.random.uniform(-1.0, 1.0))
    center = float(np.clip(center, -max_center_allowed, max_center_allowed))

    p_min = center - span
    p_max = center + span

    # Biztosítjuk, hogy a barrier közepével együtt a pályán belül maradjon
    min_bound = -env.max_x + env.barrier_half + 0.25
    max_bound = env.max_x - env.barrier_half - 0.25
    p_min = float(np.clip(p_min, min_bound, max_bound - 0.4))
    p_max = float(np.clip(p_max, p_min + 0.4, max_bound))

    return p_min, p_max

def update_patrol_barrier(env, patrol_min, patrol_max, speed=0.45):
    """
    A barrier [patrol_min, patrol_max] között járőrözik.
    Ha eléri a patrol_max vagy patrol_min határt, megfordítja a sebességét (speed *= -1).
    """
    if abs(env.barrier_vel) < 1e-6:
        env.barrier_vel = speed if env.barrier_center <= 0.5 * (patrol_min + patrol_max) else -speed

    next_center = env.barrier_center + env.barrier_vel * env.tau
    if next_center >= patrol_max:
        next_center = patrol_max
        env.barrier_vel = -abs(env.barrier_vel)
    elif next_center <= patrol_min:
        next_center = patrol_min
        env.barrier_vel = abs(env.barrier_vel)

    env.barrier_center = float(next_center)


def compute_desired_target_x(env, patrol_min, patrol_max, delta=0.85, margin=0.35):
    """
    Alap cél: 0.0 (közép).
    Ha a barrier az útvonalon/közelben van, a cél a barrier szélén túlra (edge ± delta) kerül,
    a járőrözési tartomány és a pályahatárok figyelembevételével.
    """
    base_target = 0.0
    left_edge = env.barrier_center - env.barrier_half
    right_edge = env.barrier_center + env.barrier_half
    d = env._signed_dist_to_barrier(env.x)

    between = (min(env.x, base_target) <= env.barrier_center) and (
        env.barrier_center <= max(env.x, base_target)
    )
    near = d < (delta + 0.15)

    if not (between or near):
        return base_target

    if env.x >= env.barrier_center:
        cand_right = right_edge + delta
        if cand_right <= env.max_x - margin:
            return cand_right
        return max(-env.max_x + margin, left_edge - delta)
    else:
        cand_left = left_edge - delta
        if cand_left >= -env.max_x + margin:
            return cand_left
        return min(env.max_x - margin, right_edge + delta)


def gentle_cbf_filter(env, proposed_force):
    """
    Kíméletes, folyamatos CBF-szűrő: csak akkor korlátozza a barrier felé ható erőt,
    ha a kocsi közelít és a távolság szűkül, így nem rántja ki a rudat.
    """
    x = env.x
    v = env.x_dot
    d = env._signed_dist_to_barrier(x)

    away_sign = 1.0 if (x - env.barrier_center) >= 0.0 else -1.0
    v_toward = -v * away_sign

    if d > 0.30 and v_toward <= 0.05:
        return float(np.clip(proposed_force, -env.max_force, env.max_force))

    gamma = 0.25
    alpha = env.alpha
    h = d - gamma * max(v_toward, 0.0)
    min_accel_away = (v_toward - alpha * h) / max(gamma, 1e-3)
    min_force_away = env.mc * min_accel_away
    f_away_nom = proposed_force * away_sign

    if f_away_nom >= min_force_away:
        safe_f = proposed_force
    else:
        urgency = float(
            np.clip(
                np.clip((0.30 - d) / 0.30, 0.0, 1.0) + 0.5 * np.clip(v_toward / 1.0, 0.0, 1.0),
                0.0,
                1.0,
            )
        )
        target_f_away = max(f_away_nom, min_force_away)
        safe_f = ((1.0 - urgency) * f_away_nom + urgency * target_f_away) * away_sign

    return float(np.clip(safe_f, -env.max_force, env.max_force))


def run_episode(
    actor,
    env,
    delta=0.85,
    barrier_speed=0.45,
    random_patrol=True,
    default_bounds=(-1.0, 1.0),
    max_time=15.0,
    max_angle_deg=45.0,
    gui_sleep=0.01,
    verbose=True,
):
    env.reset_test()
    env.max_time = max_time
    env.max_angle = np.deg2rad(max_angle_deg)

    patrol_min, patrol_max = sample_patrol_bounds(
        env, random_range=random_patrol, default_bounds=default_bounds
    )
    env.barrier_center = float(np.clip(env.barrier_center, patrol_min, patrol_max))
    env.barrier_vel = barrier_speed if env.barrier_center <= 0.5 * (patrol_min + patrol_max) else -barrier_speed

    total_reward = 0.0
    last_log = 0.0
    min_dist = float("inf")
    bounce_count = 0
    prev_vel_sign = np.sign(env.barrier_vel)
    smoothed_target = 0.0
    reached_goal_time = None
    done = False
    fail_reason = "ok"

    # A CartPole.step() belső CBF/done logikáját kikapcsoljuk erre a tesztre,
    # hogy a saját járőröző barriert és kíméletes CBF-et tisztán lássuk.
    orig_use_cbf = env.use_cbf
    env.use_cbf = False

    if verbose:
        print(
            f"\nPatrol: [{patrol_min:+.2f}, {patrol_max:+.2f}] m | "
            f"start bar_c: {env.barrier_center:+.2f} m | half: {env.barrier_half:.2f} m | "
            f"start x: {env.x:+.2f} m | speed: {env.barrier_vel:+.2f} m/s"
        )
        print("  Time |      x | bar_c  | target | fi (deg) |   fi_dot |    Force |   Dist")

    try:
        while env.time < max_time and not env.stop_training:
            update_patrol_barrier(env, patrol_min, patrol_max, speed=barrier_speed)
            cur_sign = np.sign(env.barrier_vel)
            if cur_sign != 0 and prev_vel_sign != 0 and cur_sign != prev_vel_sign:
                bounce_count += 1
            prev_vel_sign = cur_sign

            desired_target = compute_desired_target_x(env, patrol_min, patrol_max, delta=delta)
            smoothed_target += 0.25 * (desired_target - smoothed_target)

            nom_state = build_nominal_state(env, smoothed_target)
            state_t = torch.from_numpy(nom_state).unsqueeze(0)

            with torch.no_grad():
                action, _ = actor.get_action(state_t, deterministic=True)
            force_nom = float(np.clip(action.item(), -env.max_force, env.max_force))
            force_safe = gentle_cbf_filter(env, force_nom)

            _, reward, _, _ = env.step(force_safe)
            total_reward += reward

            d = env._signed_dist_to_barrier(env.x)
            min_dist = min(min_dist, d)

            # Ellenőrizzük, hogy amikor szabad az út a 0.0 cél közelében,
            # tényleg beáll-e a kocsi a 0.0 célba
            d_to_zero = abs(0.0 - env.barrier_center) - env.barrier_half
            if (
                reached_goal_time is None
                and d_to_zero > 0.35
                and abs(env.x) < 0.25
                and abs(env.x_dot) < 0.35
                and abs(env.err()) < np.deg2rad(8.0)
            ):
                reached_goal_time = float(env.time)

            env.update_gui()
            if gui_sleep > 0:
                time.sleep(gui_sleep)

            if verbose and (env.time - last_log >= 0.1 or env.time >= max_time - 1e-9):
                print(
                    f"  {env.time:5.2f} | {env.x:+6.2f} | {env.barrier_center:+6.2f} | "
                    f"{smoothed_target:+6.2f} | {np.rad2deg(env.fi):+7.2f} | {env.fi_dot:+8.3f} | "
                    f"{env.current_force:+8.2f} | {d:+6.2f}"
                )
                last_log = env.time

            if d < 0.0:
                fail_reason = "hit_barrier"
                done = True
                break
            if abs(env.x) >= env.max_x:
                fail_reason = "wall"
                done = True
                break
            if abs(env.err()) > env.max_angle:
                fail_reason = "angle"
                done = True
                break
            if abs(env.fi_dot) > env.max_fi_dot:
                fail_reason = "fi_dot"
                done = True
                break
    finally:
        env.use_cbf = orig_use_cbf

    survived = not done
    return {
        "survived": survived,
        "reason": fail_reason,
        "time": env.time,
        "reward": total_reward,
        "min_dist": min_dist,
        "bounces": bounce_count,
        "reached_goal_time": reached_goal_time,
        "final_x": float(env.x),
    }


def test_target_shift(
    actor_path="actor_ultimate2.pth",
    episodes=10,
    delta=1.25,
    alpha=8.0,
    barrier_speed=0.45,
    random_patrol=True,
    default_bounds=(-1.0, 1.0),
    max_time=15.0,
    max_angle_deg=45.0,
):
    actor = ActorNetwork(state_dim=5, action_dim=1, hidden_size=128)
    actor.load_state_dict(torch.load(actor_path, map_location="cpu"))
    actor.eval()

    env = CartPole()
    env.use_cbf = True
    env.barrier_move = True
    env.alpha = alpha
    env.cbf_lambda = 0.0
    env.gui()

    print("=" * 78)
    print(
        f"PATROL BARRIER + TARGET SHIFT + GENTLE CBF | delta={delta:.2f} m | "
        f"speed={barrier_speed:.2f} m/s | random_patrol={random_patrol}"
    )
    print("=" * 78)

    results = []
    for ep in range(episodes):
        env.current_episode = ep + 1
        print(f"\n--- Episode {ep + 1}/{episodes} ---")
        res = run_episode(
            actor=actor,
            env=env,
            delta=delta,
            barrier_speed=barrier_speed,
            random_patrol=random_patrol,
            default_bounds=default_bounds,
            max_time=max_time,
            max_angle_deg=max_angle_deg,
            gui_sleep=0.01,
            verbose=True,
        )
        results.append(res)
        status = "SAFE / OK" if res["survived"] else f"FAIL ({res['reason']})"
        goal_str = f"{res['reached_goal_time']:.2f}s" if res["reached_goal_time"] is not None else "nem"
        print(
            f"Result: {status} | Time: {res['time']:.2f}s | final_x: {res['final_x']:+.2f} m | "
            f"goal(0.0): {goal_str} | min_dist: {res['min_dist']:+.3f} m | bounces: {res['bounces']}"
        )
        if env.stop_training:
            break

    safe_runs = sum(1 for r in results if r["survived"])
    goal_runs = sum(1 for r in results if r["reached_goal_time"] is not None)
    worst_min_dist = min(r["min_dist"] for r in results) if results else float("nan")
    print("\n" + "=" * 78)
    print(
        f"ÖSSZESÍTÉS: {safe_runs}/{len(results)} sikeres | "
        f"{goal_runs}/{len(results)} beállt a 0.0 célba | "
        f"legkisebb min_dist: {worst_min_dist:+.3f} m"
    )
    print("=" * 78)

    actor.train()


if __name__ == "__main__":
    time.sleep(1)
    test_target_shift(
        actor_path="actor_ultimate2.pth",
        episodes=10,
        delta=1.45,
        alpha=8.0,
        barrier_speed=0.25,
        random_patrol=True,
        default_bounds=(-1.0, 1.0),
        max_time=35.0,
        max_angle_deg=180.0,
    )