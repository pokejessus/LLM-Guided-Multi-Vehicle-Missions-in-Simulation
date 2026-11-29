
from mpe2 import simple_line_v1

env = simple_line_v1.parallel_env(
    N=4,
    max_cycles=200,
    continuous_actions=False,
    render_mode="human"
)

observations, infos = env.reset(seed=42)

print("Agents:", env.agents)

for step in range(200):

    if not env.agents:
        break

    actions = {
        agent: env.action_space(agent).sample()
        for agent in env.agents
    }

    observations, rewards, terminations, truncations, infos = env.step(actions)

    if step % 20 == 0:
        print(f"Step {step}")

env.close()

print("MPE2 test completed!")
