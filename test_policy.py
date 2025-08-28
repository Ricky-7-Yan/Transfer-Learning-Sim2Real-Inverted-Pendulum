import time
import pygame
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from envs.real_arm_env import RealArmEnv

# 初始化Pygame用于保持窗口
pygame.init()
screen = pygame.display.set_mode((300, 200))
pygame.display.set_caption("Sim2Real Demo - Press ESC to close")

# 创建渲染环境
env = RealArmEnv(render=True)

# 检查模型文件是否存在
model_path = "./models/real_model.zip"
if not os.path.exists(model_path):
    print(f"警告: 模型文件 {model_path} 不存在!")
    print("将使用随机策略进行演示")
    model = None
else:
    # 加载模型
    try:
        model = PPO.load(model_path)
        print("成功加载模型")
    except Exception as e:
        print(f"加载模型时出错: {e}")
        print("将使用随机策略进行演示")
        model = None

# 测试模型
obs = env.reset()
running = True
while running:
    # 处理Pygame事件
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False

    # 执行动作
    if model:
        action, _states = model.predict(obs, deterministic=True)
    else:
        action = env.action_space.sample()  # 随机动作

    obs, rewards, done, info = env.step(action)

    # 如果任务完成，重置环境
    if done:
        obs = env.reset()
        print("环境重置")

    # 短暂延迟
    time.sleep(0.01)

    # 更新Pygame显示
    pygame.display.flip()

# 关闭环境
env.close()
pygame.quit()
print("演示结束")