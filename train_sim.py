import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from envs.sim_arm_env import SimArmEnv

# 创建仿真环境
env = SimArmEnv(render=False)
env = Monitor(env)  # 添加Monitor包装器
env = DummyVecEnv([lambda: env])

# 创建PPO模型
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,  # 增加熵系数以鼓励探索
    vf_coef=0.5,
    max_grad_norm=0.5,
    tensorboard_log="./logs/sim_training/"
)

# 训练模型
print("开始在仿真环境中训练...")
model.learn(total_timesteps=100000)

# 保存模型
os.makedirs("./models", exist_ok=True)
model_path = "./models/sim_model"
model.save(model_path)
print(f"模型已保存到: {model_path}")

# 评估模型
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"仿真环境平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")

# 关闭环境
env.close()
time.sleep(1)  # 等待文件释放