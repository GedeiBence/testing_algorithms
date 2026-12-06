# ==================== test_dynamics.py ====================
import torch
import numpy as np
from itertools import product
from train.models import ActorNetwork
from train.cart_pole_sim import CartPole


def run_single_trial(actor, x0, x_dot0, fi_err0_deg, fi_dot0, max_time=8.0):
    """
    Egyetlen szimulációs futás adott kezdeti feltételekkel, sima RL-lel (CBF nélkül).
    Visszaadja, hogy sikeres volt-e (nem dőlt el, nem ment falnak),
    valamint a maximális kitérést / túlfutást.
    """
    env = CartPole()
    env.max_time = max_time

    # Kezdeti állapot beállítása közvetlenül
    env.x = float(x0)
    env.x_dot = float(x_dot0)
    env.fi = env.fi_desired + np.deg2rad(fi_err0_deg)
    env.fi_dot = float(fi_dot0)
    env.time = 0.0
    env.current_force = 0.0

    state = env.get_state()

    x_traj = [env.x]
    err_traj = [abs(env.err())]
    force_traj = []

    failed = False
    fail_reason = "ok"

    while env.time < max_time:
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action, _ = actor.get_action(state_t, deterministic=True)
        force = float(np.clip(action.item(), -env.max_force, env.max_force))
        force_traj.append(abs(force))

        state, _, done, _ = env.step(force)
        x_traj.append(env.x)
        err_traj.append(abs(env.err()))

        if abs(env.x) >= env.max_x:
            failed = True
            fail_reason = "wall"
            break
        if abs(env.err()) > env.max_angle:
            failed = True
            fail_reason = "angle"
            break
        if abs(env.fi_dot) > env.max_fi_dot:
            failed = True
            fail_reason = "fi_dot"
            break
        if done and env.time < max_time:
            failed = True
            fail_reason = "early_done"
            break

    # A kezdeti pozícióhoz viszonyított maximális elmozdulás (túlfutás / helyigény)
    dx_max = max(abs(x - x0) for x in x_traj)
    # A teljes pálya közepétől mért max kitérés
    x_abs_max = max(abs(x) for x in x_traj)
    # A végállapotban stabil-e (utolsó 1 másodpercben)
    settled = (not failed) and (abs(env.err()) < np.deg2rad(10)) and (abs(env.x_dot) < 0.3)

    return {
        "safe": not failed,
        "settled": settled,
        "reason": fail_reason,
        "dx_max": dx_max,
        "x_abs_max": x_abs_max,
        "max_angle_deg": np.rad2deg(max(err_traj)),
        "mean_force": float(np.mean(force_traj)) if force_traj else 0.0,
        "time": env.time,
    }


def evaluate_dynamics(actor_path="actor_ultimate2.pth"):
    actor = ActorNetwork(state_dim=5, action_dim=1, hidden_size=128)
    actor.load_state_dict(torch.load(actor_path, map_location="cpu"))
    actor.eval()

    # Tesztelendő kezdeti feltételek rácsa
    x0_list = [0.0, 1.0, 2.0]                     # kezdőpozíció [m]
    x_dot0_list = [-2.0, -1.0, 0.0, 1.0, 2.0]     # kezdősebesség [m/s]
    fi_err0_list = [-30, -15, 0, 15, 30]          # függőlegestől való eltérés [fok]
    fi_dot0_list = [-2.0, 0.0, 2.0]               # szögsebesség [rad/s]

    all_results = []
    safe_results = []

    print("=" * 72)
    print("DINAMIKAI HATÁROK ÉS DELTA_MAX MEGHATÁROZÁSA (SIMA RL)")
    print("=" * 72)

    for x0, x_dot0, fi_err0, fi_dot0 in product(x0_list, x_dot0_list, fi_err0_list, fi_dot0_list):
        res = run_single_trial(actor, x0, x_dot0, fi_err0, fi_dot0)
        res.update({"x0": x0, "x_dot0": x_dot0, "fi_err0": fi_err0, "fi_dot0": fi_dot0})
        all_results.append(res)
        if res["safe"] and res["settled"]:
            safe_results.append(res)

    total = len(all_results)
    safe_count = len(safe_results)
    print(f"Összes tesztelt eset: {total}")
    print(f"Biztonságos és stabilizált esetek: {safe_count} ({100.0 * safe_count / total:.1f}%)")

    if not safe_results:
        print("Nincs stabilizált eset a megadott rácson — szűkítsd a kezdeti tartományt!")
        return

    # 1. Konzervatív (legrosszabb esetre) és 95%-os kvantilis delta_max számítása
    dx_values = [r["dx_max"] for r in safe_results]
    delta_max_worst = max(dx_values)
    delta_max_p95 = float(np.percentile(dx_values, 95))

    # 2. Működő kezdeti sebesség és szögeltérés határok
    max_safe_xdot = max(abs(r["x_dot0"]) for r in safe_results)
    max_safe_angle = max(abs(r["fi_err0"]) for r in safe_results)
    max_safe_fidot = max(abs(r["fi_dot0"]) for r in safe_results)

    print("\n--- KISZÁMÍTOTT BIZTONSÁGI PARAMÉTEREK (CBF TERVEZÉSHEZ) ---")
    print(f"delta_max (legrosszabb biztonságos kitérés, dx_max): {delta_max_worst:.3f} m")
    print(f"delta_max (95%-os kvantilis):                       {delta_max_p95:.3f} m")
    print(f"Max biztonságos kezdősebesség (|x_dot0|):           {max_safe_xdot:.2f} m/s")
    print(f"Max biztonságos kezdő szögeltérés (|fi_err0|):      {max_safe_angle:.1f} deg")
    print(f"Max biztonságos kezdő szögsebesség (|fi_dot0|):     {max_safe_fidot:.2f} rad/s")

    # 3. Fékezési helyigény bontása kezdősebesség szerint (x0 = 0, függőleges közeli indulásnál)
    print("\n--- FÉKEZÉSI / KITÉRÉSI TÁVOLSÁG KEZDŐSEBESSÉG SZERINT (x0=0, |fi_err0|<=15°) ---")
    for v0 in sorted(set(x_dot0_list)):
        subset = [
            r for r in safe_results
            if r["x0"] == 0.0 and r["x_dot0"] == v0 and abs(r["fi_err0"]) <= 15
        ]
        if subset:
            max_dx_v = max(r["dx_max"] for r in subset)
            print(f"  x_dot0 = {v0:+5.2f} m/s -> max kitérés (delta): {max_dx_v:.3f} m")
        else:
            print(f"  x_dot0 = {v0:+5.2f} m/s -> NEM stabilizálható biztonságosan")

    return {
        "delta_max_worst": delta_max_worst,
        "delta_max_p95": delta_max_p95,
        "max_safe_xdot": max_safe_xdot,
        "max_safe_angle": max_safe_angle,
        "safe_results": safe_results,
    }


if __name__ == "__main__":
    evaluate_dynamics("actor_ultimate2.pth")