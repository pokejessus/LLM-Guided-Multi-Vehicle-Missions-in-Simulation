import time
import numpy as np
from dotenv import load_dotenv

from environment import create_environment
from llm_controller import HarborLLMController
from movement_controller import get_fleet_action

"""
Not really useful anymore, initially just wanted to test a seed before doing everything in experiments.py

Look at experiments.py.
"""

load_dotenv()

LAYOUT = "A"
MAX_STEPS = 400
DECISION_INTERVAL = 50
GOAL_X = 0.75
FLEET_AGENTS = ["vessel_0", "vessel_1", "vessel_2", "vessel_3"]


def parse_harbor_obs(agent_name: str, obs: np.ndarray, all_agent_names: list[str]):
    """
    Read each agent's flat observation vector to convert relative coordinates into world 
    (x, y) coordinates (own_pos + relative_offset)
    """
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


def main():
    env = create_environment(layout=LAYOUT, render=True)
    observations, infos = env.reset(seed=42)

    all_agent_names = list(env.agents)
    llm = HarborLLMController(model="gemini/gemini-3.8-flash")

    traffic_dir = -1
    tactics = {
        "formation": "wedge",
        "mode": "advance",
        "bypass_sign": 1,
        "active_vessels": FLEET_AGENTS.copy(),
        "notes": "Initial state",
    }
    prev_mode = tactics["mode"]

    for step in range(MAX_STEPS):
        if not env.agents:
            break

        parsed = {
            agent: parse_harbor_obs(agent, observations[agent], all_agent_names)
            for agent in env.agents
        }

        if "traffic_0" in parsed:
            traffic_y = parsed["traffic_0"][0][1]
            if traffic_y <= -0.65:
                traffic_dir = 1
            elif traffic_y >= 0.65:
                traffic_dir = -1

        # Build compact state payload for the high-level LLM tactician
        fleet_positions = {
            name: parsed[name][0].round(3).tolist()
            for name in FLEET_AGENTS
            if name in parsed
        }
        ref_agent = "vessel_0" if "vessel_0" in parsed else next(iter(parsed))
        ref_landmarks = parsed[ref_agent][2]
        island_pos = ref_landmarks[0][0].round(3).tolist() if ref_landmarks else None
        traffic_pos = parsed["traffic_0"][0].round(3).tolist() if "traffic_0" in parsed else None

        # Trigger LLM periodically or when vessel_0 enters/exits the island zone
        v0_x = fleet_positions.get("vessel_0", [0.0, 0.0])[0]
        island_x = island_pos[0] if island_pos else 0.0
        near_island = abs(v0_x - island_x) < 0.35
        event_trigger = (step > 0 and abs(v0_x - (island_x - 0.35)) < 0.03) or (
            step > 0 and abs(v0_x - (island_x + 0.25)) < 0.03
        )

        if step % DECISION_INTERVAL == 0 or event_trigger:
            state_payload = {
                "step": step,
                "fleet_positions": fleet_positions,
                "traffic_pos": traffic_pos,
                "island_pos": island_pos,
                "goal_x": GOAL_X,
                "near_island": near_island,
            }
            t0 = time.perf_counter()
            tactics = llm.get_tactics(state_payload, step=step)
            dt = time.perf_counter() - t0
            if tactics["mode"] != prev_mode or step % 100 == 0:
                print(
                    f"[Step {step:3d} | {dt:.2f}s] mode={tactics['mode']} "
                    f"formation={tactics['formation']} bypass={tactics['bypass_sign']} | {tactics['notes']}"
                )
                prev_mode = tactics["mode"]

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

        observations, rewards, terminations, truncations, infos = env.step(actions)

        if "vessel_0" in fleet_positions and fleet_positions["vessel_0"][0] >= GOAL_X:
            print(f"Mission completed at step {step}!")
            break

        if step % 50 == 0:
            v0 = fleet_positions.get("vessel_0", [float("nan"), float("nan")])
            print(
                f"Step {step:3d} | mode={tactics['mode']:19s} | "
                f"vessel_0=({v0[0]:+.2f}, {v0[1]:+.2f}) | "
                f"LLM live/cached={llm.live_calls}/{llm.cache_hits}"
            )

    env.close()
    print(f"Done. Total live LLM calls: {llm.live_calls}, cache hits: {llm.cache_hits}")


if __name__ == "__main__":
    main()