# ==================== test_dynamics.py ====================
import numpy as np
import torch
from itertools import product
from train.models import ActorNetwork
from train.cart_pole_sim import CartPole


def get_nom_state(env):
    """Mindig az 5 elemű nominális állapotvektort állítja elő (akkor is, ha cbf_v3 környezet van betöltve)."""
    x_norm = env.x / env.max_x
    v_norm = env.x_dot / 2.0
    e = env.err()
    sin_e = np.sin(e)
    cos_e = np.cos(e)
    w = env.fi_dot / 5.0
    return np.array([x_norm, v_norm, sin_e, cos_e, w], dtype=np.float32)


def setup_env(x0, x_dot0, fi_err0_deg, fi_dot0, max_time=10.0, max_angle_deg=45.0):
    env = CartPole()
    if hasattr(env, "use_cbf"):
        env.use_cbf = False
    if hasattr(env, "barrier_move"):
        env.barrier_move = False

    env.max_time = max_time
    env.max_angle = np.deg2rad(max_angle_deg)
    env.x = float(x0)
    env.x_dot = float(x_dot0)
    env.fi = env.fi_desired + np.deg2rad(fi_err0_deg)
    env.fi_dot = float(fi_dot0)
    env.time = 0.0
    env.current_force = 0.0
    return env


def run_nominal_trial(actor, x0, x_dot0, fi_err0_deg, fi_dot0, max_time=10.0, max_angle_deg=45.0):
    """
    Sima RL futtatása adott kezdeti feltételekkel.
    Külön méri:
      - forward_overshoot: mennyit megy még tovább a kezdeti sebesség irányába, mielőtt megáll/megfordul
      - total_excursion: max |x(t) - x0|
      - max_angle_err_deg: max szögeltérés függőlegestől
      - settled: sikerült-e megállítani és egyensúlyban tartani
    """
    env = setup_env(x0, x_dot0, fi_err0_deg, fi_dot0, max_time=max_time, max_angle_deg=max_angle_deg)
    state = get_nom_state(env)

    x_traj = [env.x]
    v_traj = [env.x_dot]
    err_traj = [abs(env.err())]
    force_traj = []

    fail_reason = "ok"

    while env.time < max_time:
        state_t = torch.from_numpy(state).unsqueeze(0)
        with torch.no_grad():
            action, _ = actor.get_action(state_t, deterministic=True)
        force = float(np.clip(action.item(), -env.max_force, env.max_force))
        force_traj.append(force)

        _, _, done, _ = env.step(force)
        state = get_nom_state(env)

        x_traj.append(env.x)
        v_traj.append(env.x_dot)
        err_traj.append(abs(env.err()))

        if abs(env.x) >= env.max_x:
            fail_reason = "wall"
            break
        if abs(env.err()) > env.max_angle:
            fail_reason = "angle"
            break
        if abs(env.fi_dot) > env.max_fi_dot:
            fail_reason = "fi_dot"
            break
        if done and env.time < max_time:
            fail_reason = "done"
            break

    # Túlfutás a kezdeti mozgás irányába (pl. ha v0 > 0, mennyivel ment x0 fölé)
    if abs(x_dot0) > 1e-6:
        dir_sign = np.sign(x_dot0)
        forward_overshoot = max(0.0, max((x - x0) * dir_sign for x in x_traj))
    else:
        forward_overshoot = max(abs(x - x0) for x in x_traj)

    total_excursion = max(abs(x - x0) for x in x_traj)
    settled = (
        fail_reason == "ok"
        and abs(env.err()) < np.deg2rad(5.0)
        and abs(env.x_dot) < 0.15
    )

    return {
        "safe": fail_reason == "ok",
        "settled": settled,
        "reason": fail_reason,
        "forward_overshoot": float(forward_overshoot),
        "total_excursion": float(total_excursion),
        "max_angle_deg": float(np.rad2deg(max(err_traj))),
        "max_force_used": float(max(abs(f) for f in force_traj)) if force_traj else 0.0,
    }


def run_disturbance_trial(actor, v0, pulse_force, pulse_duration=0.16, max_angle_deg=45.0):
    """
    A kocsi egyensúlyi helyzetből indul (x=0, fi=pi), kap egy külső erőimpulzust
    (mintha a CBF belenyúlna), majd utána a sima RL próbálja visszahozni.
    Ezzel mérjük ki, mekkora CBF-beavatkozást bír el a rúd eldőlés nélkül.
    """
    env = setup_env(0.0, v0, 0.0, 0.0, max_time=8.0, max_angle_deg=max_angle_deg)
    steps_pulse = int(round(pulse_duration / env.tau))

    for step_idx in range(int(round(8.0 / env.tau))):
        state = get_nom_state(env)
        state_t = torch.from_numpy(state).unsqueeze(0)
        with torch.no_grad():
            action, _ = actor.get_action(state_t, deterministic=True)
        f_nom = float(np.clip(action.item(), -env.max_force, env.max_force))

        if step_idx < steps_pulse:
            force = float(np.clip(f_nom + pulse_force, -env.max_force, env.max_force))
        else:
            force = f_nom

        _, _, done, _ = env.step(force)
        if abs(env.x) >= env.max_x or abs(env.err()) > env.max_angle or abs(env.fi_dot) > env.max_fi_dot:
            return False, float(np.rad2deg(abs(env.err())))
        if done and env.time < 8.0:
            return False, float(np.rad2deg(abs(env.err())))

    return True, float(np.rad2deg(abs(env.err())))


def evaluate_dynamics(actor_path="actor_ultimate2.pth"):
    actor = ActorNetwork(state_dim=5, action_dim=1, hidden_size=128)
    actor.load_state_dict(torch.load(actor_path, map_location="cpu"))
    actor.eval()

    print("=" * 78)
    print("1. LÉPÉS: VALÓDI FÉKTÁVOLSÁG / TÚLFUTÁS ÉS STABILITÁSI TARTOMÁNY (SIMA RL)")
    print("=" * 78)

    # Sűrű kezdeti feltétel-rács (a töréspontokig elmenve)
    x_dot0_list = np.round(np.arange(0.0, 4.2, 0.4), 2)       # 0.0 -> 4.0 m/s
    fi_err0_list = np.arange(-50, 55, 10)                    # -50° -> +50°
    fi_dot0_list = [-3.0, -1.5, 0.0, 1.5, 3.0]               # rad/s

    all_trials = []
    safe_trials = []

    for v0, fi0, w0 in product(x_dot0_list, fi_err0_list, fi_dot0_list):
        res = run_nominal_trial(actor, x0=0.0, x_dot0=v0, fi_err0_deg=fi0, fi_dot0=w0, max_angle_deg=55.0)
        res.update({"v0": float(v0), "fi0": float(fi0), "w0": float(w0)})
        all_trials.append(res)
        if res["safe"] and res["settled"]:
            safe_trials.append(res)

    print(f"Összes rács-teszt (x0=0): {len(all_trials)} | Stabilan megfogva: {len(safe_trials)} ({100*len(safe_trials)/len(all_trials):.1f}%)")

    # Sebességenkénti pontos túlfutás (delta) táblázat
    print("\n--- SEBESSÉG SZERINTI VALÓDI TÚLFUTÁS (delta_stop) ÉS TÚLÉLÉSI ARÁNY ---")
    print("  v0 [m/s] | Siker [%] | delta_min [m] | delta_p90 [m] | delta_max [m] | Max |fi0| túlélve")
    delta_by_v = {}
    for v0 in x_dot0_list:
        sub_all = [r for r in all_trials if r["v0"] == v0]
        sub_ok = [r for r in safe_trials if r["v0"] == v0]
        rate = 100.0 * len(sub_ok) / len(sub_all)
        if sub_ok:
            overshoots = [r["forward_overshoot"] for r in sub_ok]
            d_min = min(overshoots)
            d_p90 = float(np.percentile(overshoots, 90))
            d_max = max(overshoots)
            max_ang = max(abs(r["fi0"]) for r in sub_ok)
            delta_by_v[float(v0)] = (d_p90, d_max)
            print(f"   {v0:6.2f}  |   {rate:5.1f}%  |     {d_min:6.3f}    |     {d_p90:6.3f}    |     {d_max:6.3f}    |      {max_ang:5.1f}°")
        else:
            print(f"   {v0:6.2f}  |     0.0%  |       ---     |       ---     |       ---     |        ---")

    # Szögeltérés szerinti túlélési statisztika (v0 <= 2.0 m/s mellett)
    print("\n--- KEZDŐ SZÖGELTÉRÉS (fi0) TŰRŐKÉPESSÉG (|v0| <= 2.0 m/s) ---")
    for fi0 in sorted(set(abs(x) for x in fi_err0_list)):
        sub_all = [r for r in all_trials if abs(r["fi0"]) == fi0 and r["v0"] <= 2.0]
        sub_ok = [r for r in safe_trials if abs(r["fi0"]) == fi0 and r["v0"] <= 2.0]
        rate = 100.0 * len(sub_ok) / len(sub_all) if sub_all else 0.0
        print(f"  |fi0| = {fi0:4.1f}° -> stabilizálva: {len(sub_ok):2d}/{len(sub_all):2d} ({rate:5.1f}%)")

    # 2. LÉPÉS: CBF BEAVATKOZÁSI ERŐ (DELTA_F) TŰRŐKÉPESSÉG KIMÉRÉSE
    print("\n" + "=" * 78)
    print("2. LÉPÉS: MAXIMÁLIS BIZTONSÁGOS CBF ERŐBEAVATKOZÁS (DELTA_F_MAX)")
    print("=" * 78)
    pulse_forces = [5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100]
    safe_delta_f = {}

    for v0 in [0.0, 0.5, 1.0, 1.5, 2.0]:
        max_ok_df = 0
        for df in pulse_forces:
            ok_pos, _ = run_disturbance_trial(actor, v0=v0, pulse_force=+df, pulse_duration=0.16, max_angle_deg=45.0)
            ok_neg, _ = run_disturbance_trial(actor, v0=v0, pulse_force=-df, pulse_duration=0.16, max_angle_deg=45.0)
            if ok_pos and ok_neg:
                max_ok_df = df
            else:
                break
        safe_delta_f[v0] = max_ok_df
        print(f"  v0 = {v0:4.2f} m/s -> max biztonságos |ΔF| (160 ms impulzus): {max_ok_df:3d} N")

    # Összegző ajánlás a CBF paraméterezéshez
    realistic_ok = [r for r in safe_trials if r["v0"] <= 2.0 and abs(r["fi0"]) <= 20 and abs(r["w0"]) <= 1.5]
    delta_safe_p95 = float(np.percentile([r["forward_overshoot"] for r in realistic_ok], 95)) if realistic_ok else 0.0
    delta_safe_max = max([r["forward_overshoot"] for r in realistic_ok]) if realistic_ok else 0.0

    print("\n" + "=" * 78)
    print("ÖSSZEGZÉS A CBF-SZŰRŐ MÉRETEZÉSÉHEZ")
    print(f"  Valós fékezési / túlfutási delta (p95, v<=2 m/s, |fi|<=20°): {delta_safe_p95:.3f} m")
    print(f"  Valós fékezési / túlfutási delta (max, v<=2 m/s, |fi|<=20°): {delta_safe_max:.3f} m")
    print(f"  Javasolt max CBF erőkorlát (|ΔF_max| v=1.0 m/s-nál):        {safe_delta_f.get(1.0, 0)} N")
    print("=" * 78)


if __name__ == "__main__":
    evaluate_dynamics("actor_ultimate2.pth")