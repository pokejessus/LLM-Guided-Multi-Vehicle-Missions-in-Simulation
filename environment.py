import numpy as np

from gymnasium.utils import EzPickle
from pettingzoo.utils.conversions import parallel_wrapper_fn

from mpe2._mpe_utils.core import Agent, Landmark, World
from mpe2._mpe_utils.scenario import BaseScenario
from mpe2._mpe_utils.simple_env import SimpleEnv, make_env
"""
In this world, there are:

- 5 agents:
    - vessel_0 (slower cargo vessel, max_speed = 0.45)
    - vessel_1 - vessel_3 (faster escorts, max_speed = 0.8)
    - traffic_0 (ferry-like moving vessel), acts like a moving obstacle
- 23 landmarks:
    - landmark 0 is the central island (size = 0.20)
    - landmark 1-21 are the two horizontal rows of wall segments
"""

class HarborScenario(BaseScenario):
    """
    Creating our environment :D
    The rules, how it moves, the setup

    """

    def __init__(self, layout="A", jitter_scale=0.03):
        self.layout = layout
        self.jitter_scale = jitter_scale

    def make_world(self):
        world = World()
        world.dim_c = 0

        # Four fleet vessels + one moving traffic vessel
        world.agents = [Agent() for _ in range(5)]

        names = [
            "vessel_0",
            "vessel_1",
            "vessel_2",
            "vessel_3",
            "traffic_0"
        ]

        for i, agent in enumerate(world.agents):
            agent.name = names[i]
            agent.collide = True
            agent.silent = True
            agent.size = 0.04

            if i == 0:
                agent.max_speed = 0.45
                agent.accel = 1.5
            else:
                agent.max_speed = 0.8
                agent.accel = 3.0

        # Static landmarks: one island + two rows of channel-wall segments
        world.landmarks = []

        island = Landmark()
        island.name = "island"
        island.collide = True
        island.movable = False
        island.size = 0.20
        world.landmarks.append(island)

        for _ in [-0.85, 0.85]:
            for _ in np.linspace(-0.9, 0.9, 11):
                wall = Landmark()
                wall.name = f"wall_{len(world.landmarks)}"
                wall.collide = True
                wall.movable = False
                wall.size = 0.10
                world.landmarks.append(wall)

        return world

    def reset_world(self, world, np_random):
        colors = [
            np.array([0.85, 0.20, 0.20]),  # Cargo
            np.array([0.20, 0.40, 0.90]),
            np.array([0.20, 0.65, 0.90]),
            np.array([0.20, 0.80, 0.65]),
            np.array([0.95, 0.60, 0.10])   # Traffic
        ]

        for i, agent in enumerate(world.agents):
            agent.color = colors[i]
            agent.state.p_vel = np.zeros(2)
            agent.state.c = np.zeros(world.dim_c)

        starts = [
            [-0.75, 0.0],
            [-0.85, 0.18],
            [-0.85, -0.18],
            [-0.95, 0.0],
            [0.15, 0.0]
        ]

        # This was added so the seeds actually show a difference
        jitter = np_random.uniform(-self.jitter_scale, self.jitter_scale, size=(len(starts), 2))

        for i, (agent, position, j) in enumerate(zip(world.agents, starts, jitter)):
            pos = np.array(position, dtype=float) + j
            if i == 4:
                # Randomize traffic_0 starting y inside channel safely away from walls (+/-0.85)
                pos[1] = float(np_random.uniform(-0.50, 0.50))
            pos[0] = float(np.clip(pos[0], -0.98, 0.85))
            pos[1] = float(np.clip(pos[1], -0.68, 0.68))
            agent.state.p_pos = pos

        # Creating the two environments
        if self.layout == "A":
            island_position = [0.0, 0.0]
        elif self.layout == "B":
            island_position = [0.05, 0.20]
        else:
            raise ValueError(f"Unknown layout '{self.layout}'. Expected 'A' or 'B'.")

        world.landmarks[0].state.p_pos = np.array(island_position, dtype=float)
        world.landmarks[0].color = np.array([0.25, 0.25, 0.25])

        for i, wall in enumerate(world.landmarks[1:]):
            row = i // 11
            column = i % 11
            x = np.linspace(-0.9, 0.9, 11)[column]
            y = [-0.85, 0.85][row]
            wall.state.p_pos = np.array([x, y], dtype=float)
            wall.state.p_vel = np.zeros(2)
            wall.color = np.array([0.55, 0.55, 0.55])

    def observation(self, agent, world):
        other_agents = [
            other.state.p_pos - agent.state.p_pos
            for other in world.agents
            if other is not agent
        ]

        landmarks = [
            landmark.state.p_pos - agent.state.p_pos
            for landmark in world.landmarks
        ]

        return np.concatenate(
            [agent.state.p_vel, agent.state.p_pos]
            + other_agents
            + landmarks
        )

    def reward(self, agent, world):
        return 0.0


class raw_env(SimpleEnv, EzPickle):
    """
    How mpe2 will run the simulation loop
    """

    def __init__(
        self,
        layout="A",
        max_cycles=500,
        continuous_actions=False,
        render_mode=None,
        jitter_scale=0.03
    ):
        EzPickle.__init__(
            self,
            layout=layout,
            max_cycles=max_cycles,
            continuous_actions=continuous_actions,
            render_mode=render_mode,
            jitter_scale=jitter_scale
        )

        scenario = HarborScenario(layout=layout, jitter_scale=jitter_scale)
        world = scenario.make_world()

        SimpleEnv.__init__(
            self,
            scenario=scenario,
            world=world,
            max_cycles=max_cycles,
            render_mode=render_mode,
            continuous_actions=continuous_actions,
            dynamic_rescaling=False
        )

        self.metadata["name"] = "harbor_escort_v1"


env = make_env(raw_env)
parallel_env = parallel_wrapper_fn(env)


def create_environment(layout="A", render=True, jitter_scale=0.03):
    return parallel_env(
        layout=layout,
        max_cycles=500,
        continuous_actions=False,
        render_mode="human" if render else None,
        jitter_scale=jitter_scale
    )