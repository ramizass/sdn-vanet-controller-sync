from env.sdn_env import SDNVANETEnv
from agents.ddqn_agent import DDQNAgent

from config import *

env = SDNVANETEnv()

agent = DDQNAgent(
    STATE_SIZE,
    ACTION_SIZE
)

state = env.reset()

action = agent.select_action(state)

print()

print("Selected Action:")
print(action)

print()

print("Synchronization Interval:")
print(ACTION_SPACE[action])