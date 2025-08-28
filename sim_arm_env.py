import pybullet as p
import pybullet_data
import gym
from gym import spaces
import numpy as np
import time


class SimArmEnv(gym.Env):
    """仿真环境中的机械臂抓取任务"""

    def __init__(self, render=False):
        super(SimArmEnv, self).__init__()

        # 是否渲染图像
        self.render_mode = render

        # 动作空间: [关节1, 关节2, 关节3, 夹爪]
        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32)
        )

        # 状态空间: [机械臂关节位置, 机械臂关节速度, 目标位置, 夹爪状态]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(10,),
            dtype=np.float32
        )

        # 物理客户端
        self.physicsClient = p.connect(p.GUI if render else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # 环境参数
        self.max_steps = 200
        self.current_step = 0

        self.reset()

    def reset(self):
        """重置环境"""
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)  # 标准重力

        # 加载地面
        self.planeId = p.loadURDF("plane.urdf")

        # 加载机械臂
        self.armId = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=1)

        # 加载目标物体
        self.objectId = p.loadURDF("cube_small.urdf", [0.5, 0, 0.2])

        # 设置机械臂初始位置
        self.num_joints = p.getNumJoints(self.armId)
        self.reset_arm()

        # 初始化夹爪状态
        self.gripper_state = 0
        self.object_gripped = False

        self.current_step = 0

        return self._get_observation()

    def reset_arm(self):
        """重置机械臂到初始位置"""
        rest_poses = [0, 0, 0, 1.57, 0, -1.57, 0]
        for i in range(7):
            p.resetJointState(self.armId, i, rest_poses[i])

    def step(self, action):
        """执行动作"""
        # 处理机械臂动作
        arm_action = action[:3] * 0.1  # 缩放动作幅度
        gripper_action = action[3] > 0.5  # 二值化夹爪动作

        # 获取当前关节位置
        joint_positions = []
        for i in range(self.num_joints):
            joint_info = p.getJointState(self.armId, i)
            joint_positions.append(joint_info[0])

        # 更新关节位置
        for i in range(3):  # 只控制前3个关节简化任务
            joint_positions[i] += arm_action[i]
            p.setJointMotorControl2(
                self.armId, i, p.POSITION_CONTROL,
                targetPosition=joint_positions[i],
                force=500
            )

        # 更新夹爪状态
        if gripper_action and self.gripper_state == 0:
            # 尝试抓取
            contacts = p.getContactPoints(self.armId, self.objectId)
            if contacts:
                p.createConstraint(
                    self.armId, 6, self.objectId, -1,
                    p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0]
                )
                self.gripper_state = 1
                self.object_gripped = True
        elif not gripper_action and self.gripper_state == 1:
            # 释放物体
            p.removeAllConstraints()
            self.gripper_state = 0
            self.object_gripped = False

        # 模拟一步
        p.stepSimulation()
        if self.render_mode:
            time.sleep(1. / 240.)

        # 获取新观察值
        obs = self._get_observation()

        # 计算奖励
        reward = self._compute_reward()

        # 检查是否结束
        self.current_step += 1
        done = self.current_step >= self.max_steps

        return obs, reward, done, {}

    def _get_observation(self):
        """获取环境状态"""
        # 获取机械臂关节信息
        joint_states = p.getJointStates(self.armId, range(self.num_joints))
        joint_positions = [state[0] for state in joint_states]
        joint_velocities = [state[1] for state in joint_states]

        # 获取目标物体位置
        object_pos, _ = p.getBasePositionAndOrientation(self.objectId)

        # 组合观察值
        obs = np.concatenate([
            joint_positions[:3],  # 只使用前3个关节简化任务
            joint_velocities[:3],
            object_pos,
            [self.gripper_state]
        ]).astype(np.float32)

        return obs

    def _compute_reward(self):
        """计算奖励函数"""
        # 获取机械臂末端位置
        end_effector_pos = p.getLinkState(self.armId, 6)[0]

        # 获取目标物体位置
        object_pos, _ = p.getBasePositionAndOrientation(self.objectId)

        # 计算距离奖励
        distance = np.linalg.norm(np.array(end_effector_pos) - np.array(object_pos))
        distance_reward = -distance  # 距离越近奖励越高

        # 如果成功抓取，给予额外奖励
        grip_reward = 50.0 if self.object_gripped else 0.0

        # 如果物体被抬起，给予额外奖励
        lift_reward = 0.0
        if self.object_gripped:
            object_height = object_pos[2]
            lift_reward = 10.0 * (object_height - 0.2)  # 基础高度为0.2

        return distance_reward + grip_reward + lift_reward

    def close(self):
        """关闭环境"""
        p.disconnect()