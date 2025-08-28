import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from envs.real_arm_env import RealArmEnv

# 等待一段时间确保模型文件已释放
time.sleep(2)

# 检查模型文件是否存在
model_path = "./models/sim_model.zip"
if not os.path.exists(model_path):
    print(f"错误: 模型文件 {model_path} 不存在!")
    print("请先运行 train_sim.py 训练仿真模型")
    exit(1)

# 创建"现实"环境
env = RealArmEnv(render=False)
env = Monitor(env)  # 添加Monitor包装器
env = DummyVecEnv([lambda: env])

# 加载在仿真环境中训练的模型
try:
    model = PPO.load(model_path, env=env)
    print("成功加载仿真模型")
except Exception as e:
    print(f"加载模型时出错: {e}")
    print("创建新模型...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0001,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5
    )

# 设置更小的学习率以适应新环境
model.learning_rate = 0.0001

# 在现实环境中微调
print("开始在现实环境中微调...")
model.learn(total_timesteps=20000)

# 保存微调后的模型
real_model_path = "./models/real_model"
model.save(real_model_path)
print(f"微调后的模型已保存到: {real_model_path}")

# 评估微调后的模型
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"现实环境平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")

# 关闭环境
env.close()
time.sleep(1)  # 等待文件释放