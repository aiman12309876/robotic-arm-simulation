import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

class RoboticArm:
    def __init__(self):
        self.L1 = 10
        self.L2 = 8
        self.L3 = 6
        self.L4 = 5
        self.L5 = 4
        self.L6 = 3
        self.joint_angles = [0, 0, 0, 0, 0, 0]

    def forward_kinematics(self, angles):
        theta1, theta2, theta3, theta4, theta5, theta6 = angles

        x = self.L2 * math.cos(theta1) * math.cos(theta2) + self.L3 * math.cos(theta1) * math.cos(theta2 + theta3)
        y = self.L2 * math.sin(theta1) * math.cos(theta2) + self.L3 * math.sin(theta1) * math.cos(theta2 + theta3)
        z = self.L1 + self.L2 * math.sin(theta2) + self.L3 * math.sin(theta2 + theta3)

        return [x, y, z]

    def inverse_kinematics(self, target_x, target_y, target_z):
        r = math.sqrt(target_x**2 + target_y**2)
        s = target_z - self.L1

        max_reach = self.L2 + self.L3
        min_reach = abs(self.L2 - self.L3)
        d = math.sqrt(r**2 + s**2)

        if d > max_reach or d < min_reach:
            return None

        cos_theta3 = (self.L2**2 + self.L3**2 - d**2) / (2 * self.L2 * self.L3)
        theta3 = math.acos(max(-1, min(1, cos_theta3)))

        alpha = math.atan2(s, r)
        beta = math.acos((self.L2**2 + d**2 - self.L3**2) / (2 * self.L2 * d))
        theta2 = alpha + beta
        theta1 = math.atan2(target_y, target_x)

        return [theta1, theta2, theta3, 0, 0, 0]

    def is_collision_free(self, path):
        obstacles = [[5, 5, 5], [-5, -5, 5], [0, 10, 2]]

        for point in path:
            for obs in obstacles:
                dist = math.sqrt((point[0] - obs[0])**2 + (point[1] - obs[1])**2 + (point[2] - obs[2])**2)
                if dist < 2:
                    return False
        return True

    def generate_path(self, start, target):
        path = []
        steps = 20

        for i in range(steps + 1):
            t = i / steps
            x = start[0] + (target[0] - start[0]) * t
            y = start[1] + (target[1] - start[1]) * t
            z = start[2] + (target[2] - start[2]) * t
            path.append([x, y, z])

        return path

def visualize_arm(arm, path, target):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], path[:, 2], 'b-', linewidth=2, label='Path')

    obstacles = [[5, 5, 5], [-5, -5, 5], [0, 10, 2]]
    for obs in obstacles:
        ax.scatter(obs[0], obs[1], obs[2], c='red', s=100, marker='o', label='Obstacle')

    ax.scatter(target[0], target[1], target[2], c='green', s=200, marker='*', label='Target')
    ax.scatter(path[0][0], path[0][1], path[0][2], c='orange', s=200, marker='^', label='Start')

    ax.set_xlabel('X (cm)')
    ax.set_ylabel('Y (cm)')
    ax.set_zlabel('Z (cm)')
    ax.set_title('Robotic Arm Path Planning')
    ax.legend()
    ax.set_xlim(-15, 15)
    ax.set_ylim(-15, 15)
    ax.set_zlim(0, 20)

    plt.show()

def main():
    print("\n" + "=" * 60)
    print("   ROBOTIC ARM KINEMATICS & PATH PLANNING")
    print("=" * 60)

    arm = RoboticArm()
    print("\nRobotic Arm initialized")
    print("Link lengths: L1=" + str(arm.L1) + "cm, L2=" + str(arm.L2) + "cm, L3=" + str(arm.L3) + "cm")

    start = [0, 0, 15]
    target = [8, 6, 10]

    print("\nStart Position: " + str(start))
    print("Target Position: " + str(target))

    print("\nGenerating smooth trajectory...")
    path = arm.generate_path(start, target)
    print("Path generated with " + str(len(path)) + " waypoints")

    print("\nChecking for collisions...")
    if arm.is_collision_free(path):
        print("Path is collision-free")
    else:
        print("Collision detected")

    print("\nCalculating Inverse Kinematics for target...")
    ik_solution = arm.inverse_kinematics(target[0], target[1], target[2])

    if ik_solution:
        print("IK Solution found")
        print("Joint angles: " + str([round(math.degrees(a), 2) for a in ik_solution]) + " degrees")
    else:
        print("Target unreachable")

    print("\nGenerating 3D visualization...")
    visualize_arm(arm, path, target)

    print("\n" + "=" * 60)
    print("   SIMULATION COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()