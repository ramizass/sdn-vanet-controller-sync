from env.sdn_env import SDNVANETEnv

env = SDNVANETEnv()

state = env.reset()

print("Initial State:")
print(state)

action = 0

next_state, reward, done, info = env.step(action)

print()

print("Next State:")
print(next_state)

print()

print("Reward:")
print(reward)

print()

print("Info:")
print(info)