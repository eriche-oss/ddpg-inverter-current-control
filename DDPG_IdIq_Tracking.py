
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from scipy.linalg import expm
import torch
from copy import deepcopy
from stable_baselines3 import DDPG
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor


class RewardLoggerCallback(BaseCallback):
    def __init__(self, check_freq=10, patience=50000000000000, min_delta=1.0, verbose=1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_reward = 0.0
        self.check_freq = check_freq
        self.patience = patience
        self.min_delta = min_delta
        self.no_improve_count = 0
        self.best_avg_reward = -np.inf

    def _on_step(self) -> bool:
        reward = self.locals['rewards'][0]
        done = self.locals['dones'][0]
        self.episode_reward += reward
        if done:
            self.episode_rewards.append(self.episode_reward)
            if self.verbose:
                print(f"Episode {len(self.episode_rewards)} - Reward: {self.episode_reward:.2f}")
            self.episode_reward = 0.0

            if len(self.episode_rewards) % self.check_freq == 0:
                recent_avg = np.mean(self.episode_rewards[-self.check_freq:])
                if recent_avg - self.best_avg_reward > self.min_delta:
                    self.best_avg_reward = recent_avg
                    self.no_improve_count = 0
                else:
                    self.no_improve_count += 1

                if self.no_improve_count >= self.patience:
                    print("Early stopping: reward has saturated.")
                    return False  
        return True

class StateSpaceEnv(gym.Env):
    def __init__(self, A, B, C, D, P_ref, Q_ref, V_dq_ref):
        super(StateSpaceEnv, self).__init__()

        self.t = 0
        self.A = np.array(A, dtype=np.float32)
        self.B = np.array(B, dtype=np.float32)
        self.C = np.array(C, dtype=np.float32)
        self.D = np.array(D, dtype=np.float32)
        self.dt = dt
        self.integral_error = np.zeros(2, dtype=np.float32)  

        self.state_dim = self.A.shape[0]
        self.input_dim = self.B.shape[1]
        self.output_dim = self.C.shape[0]

        self.P_ref_base = P_ref  
        self.P_ref_offset = 0.0  

        self.Q_ref_base = Q_ref 
        self.Q_ref_offset = 0.0
        self.V_dq_ref = np.array(V_dq_ref, dtype=np.float32)

        obs_dim = 4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.Vdc = 1500.0
        self.Vmax = np.sqrt(3/8) * self.Vdc

        # self.action_space = spaces.Box(
        #     low=np.array([-600, -600], dtype=np.float32),
        #     high=np.array([600, 600], dtype=np.float32),
        #     dtype=np.float32
        # )
        self.action_space = spaces.Box(
            low=np.array([-self.Vmax, -self.Vmax], dtype=np.float32),
            high=np.array([self.Vmax, self.Vmax], dtype=np.float32),
            dtype=np.float32
        )

        self.state = np.random.uniform(
            low=[100, 0, 100, 0, -10, -10],
            high=[200, 0, 200, 0, 400, 10],
            size=self.state_dim
        ).astype(np.float32)

        self.R1 = R1
        self.L1_nom = L1
        self.R2 = R2
        self.L2 = L2
        self.Cc = Cc
        self.w = w

        # choose randomness level (ONLY L1 changes)
        self.L1_rand_frac = 0.20
        self.L1 = self.L1_nom
        self.build_AB_from_params()
        self.discretize()

    def build_AB_from_params(self):
        R1, L1, R2, L2, Cc = self.R1, self.L1, self.R2, self.L2, self.Cc
        w = self.w
        self.A = np.array([
            [-R1/L1, w, 0, 0, -1/L1, 0],
            [-w, -R1/L1, 0, 0, 0, -1/L1],
            [0, 0, -R2/L2, w, 1/L2, 0],
            [0, 0, -w, -R2/L2, 0, 1/L2],
            [1/Cc, 0, -1/Cc, 0, 0, 0],
            [0, 1/Cc, 0, -1/Cc, 0, 0]
        ], dtype=np.float32)
        self.B = np.array([
            [1/L1, 0],
            [0, 1/L1],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0]
        ], dtype = np.float32)
        
    def discretize(self):
        self.A_d = expm(self.A * self.dt)
        A_inv = np.linalg.inv(self.A)
        self.B_d = A_inv @ (self.A_d - np.eye(self.A.shape[0])) @ self.B
            
    def reference_current_calc(self):
        V_d, V_q = self.V_dq_ref
        eps = 1e-6
        P_total = self.P_ref_base + self.P_ref_offset
        Q_total = self.Q_ref_base + self.Q_ref_offset

        
        I_d_ref = (2 * P_total) / (3 * (V_d + eps))
        I_q_ref = -(2 * Q_total) / (3 * (V_d + eps))

        return I_d_ref, I_q_ref

    def get_obs(self, I_d_ref, I_q_ref):
        I_d, I_q = self.C @ self.state
        error = np.array([I_d_ref - I_d, I_q_ref - I_q], dtype=np.float32) * 0.01
        # error = np.clip(error, -100, 100)*0.01
        self.integral_error += error
        # ref = np.array([I_d_ref, I_q_ref], dtype = np.float32)*0.1
        obs = np.concatenate([error, self.integral_error],dtype=np.float32)
        return obs

    def step(self, action):
        # action = np.clip(action, self.action_space.low, self.action_space.high)
        # v_mag = np.linalg.norm(action)
        # if v_mag > self.Vmax:
        #     action = action * (self.Vmax / (v_mag + 1e-6))

        V_d_ref, V_q_ref = action

        next_state = self.A_d @ self.state + self.B_d @ action

        output = self.C @ next_state + self.D @ action
        I_d, I_q = output

        I_d_ref, I_q_ref = self.reference_current_calc()

        self.state = deepcopy(next_state)
        self.t += 1
        
        error = np.array([I_d_ref - I_d, I_q_ref - I_q], dtype=np.float32)
        # error = np.clip(error, -100, 100)
        current_error = np.sqrt(error[0] ** 2 + error[1] ** 2)
        reward = (-0.001 * current_error) 
        if self.t % 250 == 0 and self.t > 0:
            self.P_ref_offset = np.random.uniform(-50e3, 50e3)
            self.Q_ref_offset = np.random.uniform(-10e3, 10e3)
            I_d_ref, I_q_ref = self.reference_current_calc()

        done = self.t >= 500
        truncated = False

        obs = self.get_obs(I_d_ref, I_q_ref)
        return obs, reward, done, truncated, {}

    def reset(self, seed=None, reset_state=True):
        super().reset(seed=seed)
        if reset_state:
            self.state = np.random.uniform(
                low=[100, 0, 100, 0, -10, -10],
                high=[200, 0, 200, 0, 400, 10],
                size=self.state_dim
            ).astype(np.float32)
        self.t = 0
        self.integral_error = np.zeros(2, dtype = np.float32)
        self.P_ref_offset = 0.0
        self.Q_ref_offset = 0.0
        delta = self.L1_nom * np.random.uniform(- self.L1_rand_frac,
                                                  self.L1_rand_frac)
        self.L1 = self.L1_nom + delta
        self.build_AB_from_params()
        self.discretize()
        I_d_ref, I_q_ref = self.reference_current_calc()
        obs = self.get_obs(I_d_ref, I_q_ref)
        return obs, {}

# Define system parameters
R1, L1, R2, L2, Cc = 1.0, 500e-6, 1.0, 150e-6, 100e-6
dt = 5e-5
w = 2 * np.pi * 60

# Define matrices
A = [[-R1/L1, w, 0, 0, -1/L1, 0],
     [-w, -R1/L1, 0, 0, 0, -1/L1],
     [0, 0, -R2/L2, w, 1/L2, 0],
     [0, 0, -w, -R2/L2, 0, 1/L2],
     [1/Cc, 0, -1/Cc, 0, 0, 0],
     [0, 1/Cc, 0, -1/Cc, 0, 0]]

B = [[1/L1, 0],
     [0, 1/L1],
     [0, 0],
     [0, 0],
     [0, 0],
     [0, 0]]

C = [[1, 0, 0, 0, 0, 0],
     [0, 1, 0, 0, 0, 0]]

D = [[0, 0],
     [0, 0]]

# Reference power and dq voltages
P_ref = 100e3
Q_ref = 20e3
V_dq_ref = [400 * (2**(1/2)) / (3**(1/2)), 0]


env = DummyVecEnv([lambda: StateSpaceEnv(A, B, C, D, P_ref, Q_ref, V_dq_ref)])


import torch as th
action_noise = NormalActionNoise(mean=np.zeros(2), sigma = 0.2*np.ones(2))
#policy_kwargs = dict(activation_fn=th.nn.ReLU, net_arch=[128, 128])
model = DDPG("MlpPolicy", env, verbose=2,
             learning_rate=3e-4, buffer_size=1_000_000, learning_starts=5_000,
             batch_size=256, tau=0.005, gamma=0.99, action_noise=action_noise,
             policy_kwargs=dict(
                 net_arch = dict(pi=[256, 256], qf=[256, 256]),
                 activation_fn = torch.nn.ReLU6
             ))


callback = RewardLoggerCallback()
model.learn(total_timesteps=1000000, callback=callback)
def get_loss(model):
    if hasattr(model, "logger"):
        return model.logger.name_to_value
    return None

loss_values = get_loss(model)
print(loss_values)
model.save("ddpg_Id_Iq_train")
vec_env = model.get_env()


plt.figure(figsize=(8,6))
plt.plot(callback.episode_rewards)
plt.xlim([0, 2000])
plt.ylim([-200, 50])
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Training Episode Rewards (DDPG)")
plt.grid(True)
plt.savefig('reward_curve_redesigned.pdf', dpi=600, bbox_inches='tight')
#plt.savefig("Training reward curve", dpi = 600, bbox_inches='tight')
plt.show()


id_data = []
id_ref_data = []
reward_data = []
time_data = []
pref_offset_data = []
obs = env.reset()
#state = obs[0]
base_env = env.envs[0]

step_schedule = {
    0: 0.0,
    100: 20_000.0,
    250: -35_000.0,
    500: -0.0,
}

current_offset = None

for step in range(1500):
    if step in step_schedule:
        current_offset = step_schedule[step]
        base_env.P_ref_offset = current_offset
        
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _ = env.step(action)
    #state = obs[0]
    #base_env = env.envs[0]

    x=base_env.state

    I_d, I_q = base_env.C @ x

    #state_only = state[:6]
    #I_d = state_only[2]  # i2_d
    #I_d_ref = 144.6 

    I_d_ref, I_q_ref = base_env.reference_current_calc()

    id_data.append(I_d)
    id_ref_data.append(I_d_ref)
    reward_data.append(float(reward[0]))
    time_data.append(step*base_env.dt)
    pref_offset_data.append(base_env.P_ref_offset)

    if done[0]:
        break
    print(f"Step {step}:")
    print(f"  Observation: {obs[0]}")
    print(f"  Action taken: {action[0]}")
    print(f"  I_d: {I_d:.3f}, I_d_ref: {I_d_ref:.3f}, Reward: {reward[0]:.6f}\n")

    if done[0]:
        break


id_data = np.array(id_data)
id_ref_data = np.array(id_ref_data)
reward_data = np.array(reward_data)
time_data = np.array(time_data)
pref_offset_data = np.array(pref_offset_data)


plt.figure(figsize=(12,5))

#Plot Id tracking
#plt.subplot(1, 2, 1)
#plt.plot(id_data, label = 'I_d(tracked)', color = 'b')
#plt.plot(id_ref_data, label = 'I_d(reference)', color='r', linestyle='--')
#plt.xlim([0, 500])
#plt.ylim([-50, 500])
#plt.xlabel('Time Steps')
#plt.ylabel('Current (A)')
#plt.title('I_d Tracking During Testing (DDPG)')
#plt.grid(True)
#plt.legend()
#plt.savefig("current_tracking_testing_redesigned.pdf", dpi = 600, bbox_inches='tight')



#plt.subplot(1, 2, 2)
plt.plot(reward_data, label='Reward', color ='g')
plt.xlim([-2, 500])
plt.ylim([-1, 0.05])
plt.xlabel('Time Steps')
plt.ylabel('Reward')
plt.title('Testing Reward Over Time (DDPG)')
plt.legend()
plt.grid(True)
plt.savefig("current_tracking_test_reward_redesigned.pdf", dpi = 600, bbox_inches='tight')
plt.tight_layout()
plt.show()


actor = model.actor.mu


W1 = actor[0].weight.data.numpy().T  # shape: [input_dim, hidden1]
b1 = actor[0].bias.data.numpy()

W2 = actor[2].weight.data.numpy().T  # shape: [hidden1, hidden2]
b2 = actor[2].bias.data.numpy()

W3 = actor[4].weight.data.numpy().T  # shape: [hidden2, output_dim]
b3 = actor[4].bias.data.numpy()

# Save to .mat files
import scipy.io
scipy.io.savemat("actor_weights_redesigned.mat", {
    "W1": W1, "b1": b1,
    "W2": W2, "b2": b2,
    "W3": W3, "b3": b3
})


reward_data
