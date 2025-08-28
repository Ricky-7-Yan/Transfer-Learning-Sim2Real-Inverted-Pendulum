import numpy as np
import pybullet as p

from .sim_arm_env import SimArmEnv


class RealArmEnv(SimArmEnv):
    """略有不同的'现实'环境，模拟仿真与现实之间的差异"""

    def __init__(self, render=False):
        # 模拟现实与仿真的差异
        self.gravity_offset = np.random.uniform(-0.5, 0.5)  # 重力微小变化
        self.arm_mass_offset = np.random.uniform(0.9, 1.1)  # 机械臂质量变化
        self.friction_offset = np.random.uniform(0.8, 1.2)  # 摩擦系数变化

        super(RealArmEnv, self).__init__(render)

    def reset(self):
        """重置环境并应用现实环境的差异"""
        p.resetSimulation()
        p.setGravity(0, 0, -9.8 + self.gravity_offset)

        # 加载地面
        self.planeId = p.loadURDF("plane.urdf")

        # 加载机械臂
        self.armId = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=1)

        # 调整机械臂质量 - 修复了参数设置方式
        for i in range(p.getNumJoints(self.armId)):
            # 获取当前质量
            mass = p.getDynamicsInfo(self.armId, i)[0]
            # 设置新质量
            p.changeDynamics(self.armId, i, mass=mass * self.arm_mass_offset)

        # 加载目标物体
        self.objectId = p.loadURDF("cube_small.urdf", [0.5, 0, 0.2])

        # 调整物体摩擦系数 - 修复了参数设置方式
        friction = p.getDynamicsInfo(self.objectId, -1)[1]
        p.changeDynamics(self.objectId, -1, lateralFriction=friction * self.friction_offset)

        # 设置机械臂初始位置
        self.num_joints = p.getNumJoints(self.armId)
        self.reset_arm()

        # 初始化夹爪状态
        self.gripper_state = 0
        self.object_gripped = False

        self.current_step = 0

        return self._get_observation()

    def step(self, action):
        """在现实环境中执行动作，添加噪声模拟现实不确定性"""
        # 添加动作噪声
        noise = np.random.normal(0, 0.05, size=action.shape)
        noisy_action = action + noise

        # 添加观察噪声
        obs, reward, done, info = super().step(noisy_action)
        obs_noise = np.random.normal(0, 0.01, size=obs.shape)
        noisy_obs = obs + obs_noise

        return noisy_obs, reward, done, info