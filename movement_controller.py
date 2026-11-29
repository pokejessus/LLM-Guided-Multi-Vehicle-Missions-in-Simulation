import numpy as np

"""
Low level controller
"""


def formation_slot_offsets(formation: str, mode: str = "advance", bypass_sign: int = 1):
    """
    Relative (dx, dy) offsets from a fleet anchor point for vessel_0-vessel_3.
    vessel_0 is the VIP vessel; vessel_1-vessel_3 are escorts.

    Returns a dictionary of all offsets
    """
    lane_y = 0.24 * float(bypass_sign)

    if mode == "split_around_island" or formation == "split":
        return {
            "vessel_0": np.array([0.04, lane_y]),
            "vessel_1": np.array([0.12, lane_y + 0.14]),
            "vessel_2": np.array([0.02, -lane_y]),
            "vessel_3": np.array([-0.14, lane_y]),
        }

    if formation == "line_abreast":
        return {
            "vessel_0": np.array([0.00, 0.00]),
            "vessel_1": np.array([0.00, 0.16]),
            "vessel_2": np.array([0.00, -0.16]),
            "vessel_3": np.array([0.00, -0.32]),
        }

    if formation == "wedge":
        return {
            "vessel_0": np.array([0.00, 0.00]),
            "vessel_1": np.array([0.10, 0.15]),
            "vessel_2": np.array([0.10, -0.15]),
            "vessel_3": np.array([-0.14, 0.00]),
        }

    # Default fallback to wedge if an unknown formation name is passed
    return {
        "vessel_0": np.array([0.00, 0.00]),
        "vessel_1": np.array([0.10, 0.15]),
        "vessel_2": np.array([0.10, -0.15]),
        "vessel_3": np.array([-0.14, 0.00]),
    }


def compute_repulsion(pos: np.ndarray, obstacles: list[tuple[np.ndarray, float]], safe_margin: float = 0.08) -> np.ndarray:
    """
    Loops over nearby vessels/landmark. Whenever an object is closer than safe_margin,
    it adds a smooth push-away vector pinting from the obstacle toward pos.
    """
    repulsion = np.zeros(2, dtype=float)

    for obs_pos, obs_radius in obstacles:
        diff = pos - obs_pos
        dist = float(np.linalg.norm(diff))
        effective_dist = max(dist - obs_radius, 1e-4)

        if effective_dist < safe_margin and dist > 1e-6:
            strength = ((safe_margin - effective_dist) / safe_margin) ** 2
            repulsion += (diff / dist) * strength

    return repulsion


def get_fleet_action(agent_name: str,
    own_pos: np.ndarray,
    anchor_pos: np.ndarray,
    formation: str,
    mode: str,
    goal_x: float,
    other_positions: dict[str, np.ndarray],
    landmark_positions: list[tuple[np.ndarray, float]],
    bypass_sign: int = 1,
    k_form: float = 2.2,
    k_goal: float = 1.4,
    k_rep: float = 1.3):
    """
    Converts formation slot tracking + obstacle/teammate avoidance into MPE2 discrete action 0-4.
    0: noop, 1: left, 2: right, 3: down, 4: up

    Outputs an integer
    """
    offsets = formation_slot_offsets(formation=formation, mode=mode, bypass_sign=bypass_sign)
    slot_pos = anchor_pos + offsets.get(agent_name, np.zeros(2))

    # If vessel_0 is near the island's x-band, guide it past the island's y-center cleanly
    if agent_name == "vessel_0" and mode == "split_around_island":
        slot_pos[1] = float(np.clip(slot_pos[1], -0.45, 0.45))

    desired_vel = k_form * (slot_pos - own_pos)
    desired_vel[0] += k_goal * np.clip(goal_x - own_pos[0], -0.4, 0.8)

    # Repulsion from teammates and landmarks (slightly softer on the island when splitting
    # so the vessel isn't pushed backward if already aligned with its bypass lane)
    obstacles: list[tuple[np.ndarray, float]] = [
        (other_pos, 0.045)
        for other_name, other_pos in other_positions.items()
        if other_name != agent_name
    ]

    for idx, (lm_pos, lm_radius) in enumerate(landmark_positions):
        r = lm_radius * (0.75 if (idx == 0 and mode == "split_around_island") else 1.0)
        obstacles.append((lm_pos, r))

    desired_vel += k_rep * compute_repulsion(own_pos, obstacles)

    if np.linalg.norm(desired_vel) < 0.03:
        return 0

    dx, dy = desired_vel[0], desired_vel[1]
    if abs(dx) >= abs(dy):
        return 2 if dx > 0 else 1
    return 4 if dy > 0 else 3


def get_slot_offset(agent_name: str, formation: str, mode: str, bypass_sign: int = 1) -> np.ndarray:
    """
    Return a single relative (dx, dy) slot offset from anchor_pos (the origin of the formation) for the fleet vessels.
    """
    sign = 1 if int(bypass_sign) >= 0 else -1
    lane_y = 0.24 * float(sign)

    if mode == "split_around_island" or formation == "split":
        offsets = {
            "vessel_0": np.array([0.04, lane_y]),
            "vessel_1": np.array([0.12, lane_y + 0.12 * sign]),
            "vessel_2": np.array([0.02, -lane_y]),
            "vessel_3": np.array([-0.14, lane_y]),
        }
    elif formation == "line_abreast":
        offsets = {
            "vessel_0": np.array([0.00, 0.00]),
            "vessel_1": np.array([0.00, 0.16]),
            "vessel_2": np.array([0.00, -0.16]),
            "vessel_3": np.array([0.00, -0.32]),
        }
    else:
        offsets = {
            "vessel_0": np.array([0.00, 0.00]),
            "vessel_1": np.array([0.10, 0.15]),
            "vessel_2": np.array([0.10, -0.15]),
            "vessel_3": np.array([-0.14, 0.00]),
        }

    return offsets.get(agent_name, np.zeros(2, dtype=float))