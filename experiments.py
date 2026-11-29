import argparse
import csv
import json
import os
import time
import dspy
import numpy as np
from dotenv import load_dotenv

from environment import create_environment
from llm_controller import HarborLLMController, HarborTacticsSignature, _extract_json_object
from movement_controller import get_fleet_action, get_slot_offset

load_dotenv()

"""
This is the real main where I run the experiments for everything
"""


FLEET_AGENTS = ["vessel_0", "vessel_1", "vessel_2", "vessel_3"]
ALL_AGENTS = FLEET_AGENTS + ["traffic_0"]
GOAL_X = 0.75
MAX_STEPS = 400
DECISION_INTERVAL = 50
VESSEL_RADIUS = 0.04


class NaiveLLMController:
    """
    Uncached, unvalidated LLM tactician with no fallback safety net.
    """

    def __init__(self, model: str = "gemini/gemini-3.8-flash", temperature: float = 0.1, timeout: float = 25.0):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment or .env")
        self.lm = dspy.LM(model=model, api_key=api_key, temperature=temperature, timeout=timeout)
        dspy.configure(lm=self.lm)
        self.predictor = dspy.Predict(HarborTacticsSignature)
        self.live_calls = 0
        self.errors = 0

    def get_tactics(self, state_payload: dict) -> dict:
        self.live_calls += 1
        pred = self.predictor(mission_state=json.dumps(state_payload))
        parsed = _extract_json_object(pred.tactical_plan_json)
        return {
            "formation": parsed["formation"],
            "mode": parsed["mode"],
            "bypass_sign": int(parsed["bypass_sign"]),
            "active_vessels": list(parsed["active_vessels"]),
        }


def parse_harbor_obs(agent_name: str, obs: np.ndarray, all_agent_names: list[str]):
    """
    Convert flat MPE observation offsets into world coordinates and (pos, radius) landmarks.
    """
    obs = np.asarray(obs, dtype=float)
    own_pos = obs[2:4].copy()
    other_names = [name for name in all_agent_names if name != agent_name]

    other_positions = {}
    idx = 4
    for name in other_names:
        other_positions[name] = own_pos + obs[idx : idx + 2]
        idx += 2

    landmark_positions = []
    landmark_idx = 0
    while idx + 1 < len(obs):
        lm_pos = own_pos + obs[idx : idx + 2]
        radius = 0.20 if landmark_idx == 0 else 0.10
        landmark_positions.append((lm_pos, radius))
        idx += 2
        landmark_idx += 1

    return own_pos, other_positions, landmark_positions


def compute_step_metrics(parsed, tactics, anchor_pos):
    # Safety metrics cover all present fleet vessels every step
    all_present_fleet = [a for a in FLEET_AGENTS if a in parsed]

    active_set = set(tactics.get("active_vessels", FLEET_AGENTS))
    escort_targets = [
        a for a in FLEET_AGENTS
        if a != "vessel_0" and a in parsed and a in active_set
    ]

    min_clearance = float("inf")
    collisions = 0
    vessel_collision_dist = 2 * VESSEL_RADIUS
    slot_dists = []

    for a in escort_targets:
        pos_a = parsed[a][0]
        target_slot = np.asarray(anchor_pos, dtype=float) + get_slot_offset(
            agent_name=a,
            formation=tactics.get("formation", "wedge"),
            mode=tactics.get("mode", "advance"),
            bypass_sign=tactics.get("bypass_sign", 1),
        )
        slot_dists.append(float(np.linalg.norm(pos_a - target_slot)))

    for i, a in enumerate(all_present_fleet):
        pos_a, other_pos_a, landmarks_a = parsed[a]

        for b in all_present_fleet[i + 1 :]:
            pos_b = parsed[b][0]
            edge_dist = float(np.linalg.norm(pos_a - pos_b)) - vessel_collision_dist
            min_clearance = min(min_clearance, edge_dist)
            if edge_dist < 0.0:
                collisions += 1

        if "traffic_0" in other_pos_a:
            traf_edge_dist = (
                float(np.linalg.norm(pos_a - other_pos_a["traffic_0"])) - vessel_collision_dist
            )
            min_clearance = min(min_clearance, traf_edge_dist)
            if traf_edge_dist < 0.0:
                collisions += 1

        for lm_pos, lm_radius in landmarks_a:
            lm_edge_dist = float(np.linalg.norm(pos_a - lm_pos)) - (lm_radius + VESSEL_RADIUS)
            min_clearance = min(min_clearance, lm_edge_dist)
            if lm_edge_dist < 0.0:
                collisions += 1

    if min_clearance == float("inf"):
        min_clearance = np.nan

    step_formation_err = float(np.mean(slot_dists)) if slot_dists else np.nan
    return min_clearance, collisions, step_formation_err


def run_episode(layout, seed, policy="rule_tactician", render=False, jitter_scale=0.03):
    rng = np.random.default_rng(seed)
    env = create_environment(layout=layout, render=render, jitter_scale=jitter_scale)
    observations, _ = env.reset(seed=seed)
    last_trigger_step = -10

    all_agent_names = list(env.agents) if env.agents else list(ALL_AGENTS)

    llm_ctrl = HarborLLMController(model="gemini/gemini-3.8-flash") if policy == "llm_two_layer" else None
    naive_ctrl = NaiveLLMController(model="gemini/gemini-3.8-flash") if policy == "naive_llm" else None

    tactics = {
        "formation": "wedge",
        "mode": "advance",
        "bypass_sign": 1,
        "active_vessels": list(FLEET_AGENTS),
        "notes": "Initial state",
    }

    traffic_dir = int(rng.choice([-1, 1]))
    completed = False
    completion_step = MAX_STEPS
    max_v0_x = -float("inf")

    clearances = []
    formation_errors = []
    total_collisions = 0
    t0 = time.perf_counter()


    for step in range(MAX_STEPS):
        if not env.agents:
            break

        parsed = {
            agent: parse_harbor_obs(agent, observations[agent], all_agent_names)
            for agent in env.agents
        }

        if "traffic_0" in parsed:
            traffic_y = float(parsed["traffic_0"][0][1])
            if traffic_y <= -0.65:
                traffic_dir = 1
            elif traffic_y >= 0.65:
                traffic_dir = -1

        fleet_positions = {
            name: parsed[name][0].round(3).tolist()
            for name in FLEET_AGENTS
            if name in parsed
        }
        ref_agent = "vessel_0" if "vessel_0" in parsed else next(iter(parsed))
        ref_landmarks = parsed[ref_agent][2]
        island_pos = ref_landmarks[0][0].round(3).tolist() if ref_landmarks else None
        traffic_pos = parsed["traffic_0"][0].round(3).tolist() if "traffic_0" in parsed else None

        v0_x = float(fleet_positions.get("vessel_0", [0.0, 0.0])[0])
        if "vessel_0" in fleet_positions:
            max_v0_x = max(max_v0_x, v0_x)

        island_x = float(island_pos[0]) if island_pos else 0.0
        island_y = float(island_pos[1]) if island_pos else 0.0
        near_island = abs(v0_x - island_x) < 0.35

        raw_event = (step > 0 and abs(v0_x - (island_x - 0.35)) < 0.03) or (
            step > 0 and abs(v0_x - (island_x + 0.25)) < 0.03
        )
        event_trigger = raw_event and (step - last_trigger_step >= 10)
        if event_trigger:
            last_trigger_step = step

        # fixed_baseline never switches tactics; stays fixed wedge + advance
        if policy != "fixed_baseline" and (step % DECISION_INTERVAL == 0 or event_trigger):
            state_payload = {
                "step": step,
                "fleet_positions": fleet_positions,
                "traffic_pos": traffic_pos,
                "island_pos": island_pos,
                "goal_x": GOAL_X,
                "near_island": near_island,
            }
            if policy == "llm_two_layer" and llm_ctrl is not None:
                tactics = llm_ctrl.get_tactics(state_payload, step=step)
            elif policy == "naive_llm" and naive_ctrl is not None:
                try:
                    tactics = naive_ctrl.get_tactics(state_payload)
                except Exception as exc:
                    naive_ctrl.errors += 1
                    tactics["notes"] = f"Naive error: {str(exc)[:80]}"
            elif policy == "rule_tactician":
                traf_y = float(traffic_pos[1]) if traffic_pos else 0.0
                if near_island:
                    bypass = -1 if traf_y > island_y else 1
                    tactics = {
                        "formation": "split",
                        "mode": "split_around_island",
                        "bypass_sign": bypass,
                        "active_vessels": list(FLEET_AGENTS),
                        "notes": "deterministic_split",
                    }
                elif v0_x > island_x + 0.25:
                    tactics = {
                        "formation": "wedge",
                        "mode": "reform",
                        "bypass_sign": 1,
                        "active_vessels": list(FLEET_AGENTS),
                        "notes": "deterministic_reform",
                    }
                else:
                    tactics = {
                        "formation": "wedge",
                        "mode": "advance",
                        "bypass_sign": 1,
                        "active_vessels": list(FLEET_AGENTS),
                        "notes": "deterministic_advance",
                    }

        anchor_for_metric = parsed["vessel_0"][0] if "vessel_0" in parsed else parsed[ref_agent][0]
        step_clearance, step_collisions, step_form_err = compute_step_metrics(
            parsed, tactics, anchor_for_metric
        )
        if not np.isnan(step_clearance):
            clearances.append(step_clearance)
        if not np.isnan(step_form_err):
            formation_errors.append(step_form_err)
        total_collisions += step_collisions

        actions = {}
        active_set = set(tactics.get("active_vessels", FLEET_AGENTS))

        for agent in env.agents:
            if agent == "traffic_0":
                actions[agent] = 4 if traffic_dir > 0 else 3
                continue

            if agent not in active_set:
                actions[agent] = 0
                continue

            own_pos, other_pos, landmarks = parsed[agent]
            anchor_pos = (
                parsed["vessel_0"][0]
                if "vessel_0" in parsed and "vessel_0" in active_set
                else own_pos
            )

            actions[agent] = get_fleet_action(
                agent_name=agent,
                own_pos=own_pos,
                anchor_pos=anchor_pos,
                formation=tactics["formation"],
                mode=tactics["mode"],
                goal_x=GOAL_X,
                other_positions=other_pos,
                landmark_positions=landmarks,
                bypass_sign=tactics["bypass_sign"],
            )

        observations, _, terminations, truncations, _ = env.step(actions)

        if "vessel_0" in fleet_positions and fleet_positions["vessel_0"][0] >= GOAL_X:
            completed = True
            completion_step = step + 1
            break

        if all(terminations.values()) or all(truncations.values()):
            break

    elapsed_s = time.perf_counter() - t0
    env.close()

    live_calls = llm_ctrl.live_calls if llm_ctrl else (naive_ctrl.live_calls if naive_ctrl else 0)
    cache_hits = llm_ctrl.cache_hits if llm_ctrl else 0
    fallbacks = llm_ctrl.fallbacks if llm_ctrl else (naive_ctrl.errors if naive_ctrl else 0)

    return {
        "layout": layout,
        "policy": policy,
        "seed": seed,
        "completed": int(completed),
        "completion_step": completion_step,
        "max_v0_x": round(max_v0_x, 3) if max_v0_x != -float("inf") else np.nan,
        "min_clearance": round(float(np.min(clearances)), 4) if clearances else np.nan,
        "mean_clearance": round(float(np.mean(clearances)), 4) if clearances else np.nan,
        "formation_error": round(float(np.mean(formation_errors)), 4) if formation_errors else np.nan,
        "collisions": total_collisions,
        "live_calls": live_calls,
        "cache_hits": cache_hits,
        "fallbacks": fallbacks,
        "elapsed_s": round(elapsed_s, 3),
    }


def print_summary(rows: list[dict]):
    print("\n=== Mean +/- Std (Min - Max) Across Seeds ===")
    groups = []
    for r in rows:
        key = (r["layout"], r["policy"])
        if key not in groups:
            groups.append(key)

    for layout, policy in groups:
        sub = [r for r in rows if r["layout"] == layout and r["policy"] == policy]

        def fmt(col, dec=2):
            vals = np.array([float(x[col]) for x in sub if x[col] is not None and not np.isnan(float(x[col]))], dtype=float)
            if len(vals) == 0:
                return "N/A"
            return f"{vals.mean():.{dec}f}+/-{vals.std():.{dec}f} [{vals.min():.{dec}f}, {vals.max():.{dec}f}]"

        print(
            f"Layout={layout} | Policy={policy:14s} | "
            f"Steps={fmt('completion_step', 1)} | "
            f"FormErr={fmt('formation_error', 3)} | "
            f"MinClear={fmt('min_clearance', 3)} | "
            f"Coll={fmt('collisions', 1)}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["fixed_baseline", "rule_tactician", "llm_two_layer"],
        choices=["fixed_baseline", "rule_tactician", "llm_two_layer", "naive_llm"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    parser.add_argument("--layouts", nargs="+", default=["A", "B"], choices=["A", "B"])
    parser.add_argument("--out-csv", default=os.path.join("results", "experiment_runs.csv"))
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    rows = []

    for layout in args.layouts:
        for policy in args.policies:
            for seed in args.seeds:
                row = run_episode(layout=layout, seed=seed, policy=policy, render=False)
                rows.append(row)
                print(
                    f"Layout={row['layout']} | Policy={row['policy']:14s} | Seed={row['seed']:2d} | "
                    f"Done={row['completed']} @ step {row['completion_step']:3d} | "
                    f"FormErr={row['formation_error']:.3f} | MinClear={row['min_clearance']:+.4f} | "
                    f"Coll={row['collisions']:2d} | Live/Cache/Fb={row['live_calls']}/{row['cache_hits']}/{row['fallbacks']}"
                )

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} episode records to {args.out_csv}")
    print_summary(rows)


if __name__ == "__main__":
    main()