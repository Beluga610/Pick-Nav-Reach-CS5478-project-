import numpy as np
import pybullet as p
import trimesh
from utils import closest_joint_values
import heapq

# ==============================================================================
# 1. A* Planner
# ==============================================================================
class AStarPlanner:
    # Grid-based A* planner with safety padding around obstacles.
    def __init__(self, resolution=0.1, padding=0.45):
        self.res = resolution
        self.padding = padding

    def plan(self, start_pos, goal_pos, obstacle_pos_list):
        # Calculate grid boundaries
        all_x = [p[0] for p in obstacle_pos_list] + [start_pos[0], goal_pos[0]]
        all_y = [p[1] for p in obstacle_pos_list] + [start_pos[1], goal_pos[1]]
        min_x, max_x = min(all_x) - 2.5, max(all_x) + 2.5
        min_y, max_y = min(all_y) - 2.5, max(all_y) + 2.5

        def to_grid(pos):
            return (int(round((pos[0] - min_x) / self.res)),
                    int(round((pos[1] - min_y) / self.res)))

        def to_world(grid):
            return [grid[0] * self.res + min_x, grid[1] * self.res + min_y]

        start_grid = to_grid(start_pos)
        goal_grid = to_grid(goal_pos)
        
        # Obstacle inflation
        obstacles = set()
        wall_radius = 0.5
        safe_radius = wall_radius + self.padding
        inflate_grids = int(np.ceil(safe_radius / self.res))
        safe_radius_sq = (safe_radius / self.res)**2

        for obs in obstacle_pos_list:
            ox, oy = to_grid(obs)
            for i in range(-inflate_grids, inflate_grids + 1):
                for j in range(-inflate_grids, inflate_grids + 1):
                    if i*i + j*j <= safe_radius_sq:
                        obstacles.add((ox + i, oy + j))

        # A* Search
        open_set = []
        heapq.heappush(open_set, (0, start_grid))
        came_from = {}
        g_score = {start_grid: 0}
        f_score = {start_grid: abs(start_grid[0]-goal_grid[0]) + abs(start_grid[1]-goal_grid[1])}
        
        path = []
        found = False
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == goal_grid:
                found = True
                break
            
            for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
                neighbor = (current[0] + dx, current[1] + dy)
                if neighbor in obstacles:
                    continue
                
                tentative_g_score = g_score[current] + 1
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + abs(neighbor[0]-goal_grid[0]) + abs(neighbor[1]-goal_grid[1])
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        if found:
            curr = goal_grid
            while curr in came_from:
                path.append(to_world(curr))
                curr = came_from[curr]
            path.append(to_world(start_grid))
            return path[::-1] 
        else:
            print("A* Failed: No path found.")
            return []

# ==============================================================================
# 2. Agent Class
# ==============================================================================
class State:
    INIT = 0            
    WAIT_FOR_STABLE = 1 
    COMPUTE_GRASP = 2   
    APPROACH_TABLE = 3  
    PRE_GRASP = 4       
    GRASP_EXEC = 5      
    LIFT = 6            
    RETRACT = 7         
    BACK_OFF = 8
    NAVIGATE = 9
    DONE = 99

class Agent:
    # Main agent controlling the robot state machine, IK, and navigation.
    def __init__(self, env):
        self.env = env
        self.idx_base = [0, 1, 2]
        self.idx_torso = [3]
        self.idx_head = [4, 5]
        self.idx_arm = [6, 7, 8, 9, 10, 11, 12]
        self.idx_gripper = [13, 14]
        
        self.state = State.INIT
        self.target_grasp_pose = None
        self.current_action = np.zeros(15)
        self.wait_timer = 0
        
        self.planner = AStarPlanner(resolution=0.1, padding=0.45)
        self.path = []
        self.path_idx = 0
        
        self.gripper_link_idx = -1
        for i in range(p.getNumJoints(self.env.robot_id)):
            info = p.getJointInfo(self.env.robot_id, i)
            if info[12].decode("utf-8") == "gripper_link":
                self.gripper_link_idx = i
                break

        self.reset_pose()

    # Interpolate joint positions for smooth movement
    def start_smooth_move(self, start_qpos, target_base, target_torso, target_arm, steps=60):
        self.trajectory_start_action = start_qpos.copy()
        target_full = start_qpos.copy()
        target_full[self.idx_base] = target_base
        target_full[self.idx_torso] = target_torso
        target_full[self.idx_arm] = target_arm
        
        self.trajectory_target_action = target_full
        self.trajectory_steps = steps
        self.trajectory_counter = 0
        
    def step_smooth_move(self):
        if self.trajectory_counter >= self.trajectory_steps:
            return False
        self.trajectory_counter += 1
        progress = self.trajectory_counter / self.trajectory_steps
        new_action = self.trajectory_start_action + (self.trajectory_target_action - self.trajectory_start_action) * progress
        self.current_action = new_action
        return True

    def reset_pose(self):
        self.current_action = np.zeros(15)
        self.current_action[self.idx_torso] = 0.2 
        self.current_action[self.idx_head] = [0.0, 0.0] 
        self.current_action[self.idx_arm] = [0, -0.5, 0, 1.5, 0, 1.5, 0] # "Crane" pose
        self.current_action[self.idx_gripper] = [0.05, 0.05]
        
        self.trajectory_start_action = None 
        self.trajectory_target_action = None 
        self.trajectory_steps = 0 
        self.trajectory_counter = 0 

    def update(self, obs):
        current_qpos = obs['qpos']

        if self.state == State.INIT:
            self.state = State.WAIT_FOR_STABLE
            self.wait_timer = 0
            print("Waiting for object stability...")

        elif self.state == State.WAIT_FOR_STABLE:
            self.wait_timer += 1
            if self.wait_timer > 80: 
                print("Object stable. Computing grasp...")
                self.state = State.COMPUTE_GRASP
                self.wait_timer = 0 
        
        elif self.state == State.COMPUTE_GRASP:
            self.target_grasp_pose = self.generate_grasp(obs["object_pc"], obs["object_normals"])
            if self.target_grasp_pose is not None:
                pos, orn = self.target_grasp_pose
                print(f"Grasp Point: {pos}")
                p.addUserDebugLine(pos, pos + np.array([0,0,0.2]), [1,0,0], lineWidth=3, lifeTime=0)
                self.state = State.APPROACH_TABLE
                self.sub_state = 0 
            else:
                print("Retrying calculation...")

        elif self.state == State.APPROACH_TABLE:
            if not hasattr(self, 'sub_state'): self.sub_state = 0
            if self.sub_state == 0:
                target_pos, _ = self.target_grasp_pose
                target_base_x_joint = target_pos[0] - 0.74 + 2.0
                target_base = [target_base_x_joint, 0.0, 0.0]
                target_arm = [0, -0.5, 0, 1.5, 0, 1.5, 0]
                target_torso = 0.25 
                
                print(f"Approaching... Target X={target_base_x_joint:.2f}")
                self.start_smooth_move(current_qpos, target_base, target_torso, target_arm, steps=100)
                self.sub_state = 1
            elif self.sub_state == 1:
                is_moving = self.step_smooth_move()
                self.control_gripper(0.05)
                if not is_moving:
                    self.state = State.PRE_GRASP
                    self.sub_state = 0
                    self.wait_timer = 0

        elif self.state == State.PRE_GRASP:
            if not hasattr(self, 'sub_state'): self.sub_state = 0
            if self.sub_state == 0:
                target_pos, target_orn = self.target_grasp_pose
                pre_pos = target_pos + np.array([0, 0, 0.25]) 
                
                base_sol, torso_sol, arm_sol = self.solve_ik(pre_pos, target_orn, current_qpos)
                
                current_real_base = current_qpos[self.idx_base]
                print("Lowering arm (base locked)...")
                self.start_smooth_move(current_qpos, current_real_base, torso_sol, arm_sol, steps=100)
                self.sub_state = 1
            elif self.sub_state == 1:
                is_moving = self.step_smooth_move()
                self.control_gripper(0.05)
                if not is_moving:
                    self.state = State.GRASP_EXEC
                    self.sub_state = 0
                    self.wait_timer = 0

        elif self.state == State.GRASP_EXEC:
            if not hasattr(self, 'sub_state'): self.sub_state = 0
            if self.sub_state == 0: 
                if self.wait_timer == 0: 
                    target_pos, target_orn = self.target_grasp_pose
                    base_sol, torso_sol, arm_sol = self.solve_ik(target_pos, target_orn, current_qpos)
                    current_real_base = current_qpos[self.idx_base]
                    self.start_smooth_move(current_qpos, current_real_base, torso_sol, arm_sol, steps=80)
                    self.wait_timer = 1 
                is_moving = self.step_smooth_move()
                self.control_gripper(0.05)
                if not is_moving:
                    self.sub_state = 1
                    self.wait_timer = 0
            elif self.sub_state == 1: 
                self.control_gripper(0.0) 
                self.wait_timer += 1
                if self.wait_timer > 80: 
                    self.sub_state = 2
                    self.wait_timer = 0 
                    target_pos, target_orn = self.target_grasp_pose
                    lift_pos = target_pos + np.array([0, 0, 0.4]) 
                    base_sol, torso_sol, arm_sol = self.solve_ik(lift_pos, target_orn, current_qpos)
                    current_real_base = current_qpos[self.idx_base]
                    
                    print("Grasping. Lifting slowly...")
                    self.start_smooth_move(current_qpos, current_real_base, torso_sol, arm_sol, steps=200)
                    
            elif self.sub_state == 2: 
                is_moving = self.step_smooth_move()
                self.control_gripper(0.0)
                if not is_moving:
                    print("Lift complete. Preparing to retract...")
                    self.state = State.RETRACT
                    self.sub_state = 0

        elif self.state == State.RETRACT:
            if not hasattr(self, 'sub_state'): self.sub_state = 0
            if self.sub_state == 0:
                curr_joint = current_qpos[self.idx_base]
                target_base = curr_joint
                
                # Vertical pose + folded wrist
                target_arm = [0, -1.45, 0, -0.5, 0, -1.5, 0] 
                target_torso = 0.20
                
                print("Retracting arm...")
                self.start_smooth_move(current_qpos, target_base, target_torso, target_arm, steps=200)
                self.sub_state = 1
            elif self.sub_state == 1:
                is_moving = self.step_smooth_move()
                self.control_gripper(0.0) 
                if not is_moving:
                    print("Retraction complete. Backing off...")
                    self.state = State.BACK_OFF
                    self.sub_state = 0

        elif self.state == State.BACK_OFF:
            if not hasattr(self, 'sub_state'): self.sub_state = 0
            if self.sub_state == 0:
                curr_joint = current_qpos[self.idx_base]
                target_base_x = curr_joint[0] - 1.2 
                target_base = [target_base_x, curr_joint[1], 0.0]
                
                # Keep folded pose
                target_arm = [0, -1.45, 0, -0.5, 0, -1.5, 0]
                target_torso = 0.20
                
                print("Backing off...")
                self.start_smooth_move(current_qpos, target_base, target_torso, target_arm, steps=100)
                self.sub_state = 1
            elif self.sub_state == 1:
                is_moving = self.step_smooth_move()
                self.control_gripper(0.0)
                if not is_moving:
                    print("Back-off complete. Starting Navigation.")
                    self.state = State.NAVIGATE
                    self.path = [] 

        elif self.state == State.NAVIGATE:
            if not self.path:
                print("Planning path...")
                curr_joint = current_qpos[self.idx_base]
                start_pos = [curr_joint[0] - 2.0, curr_joint[1]] 
                goal_pos = obs["goal_pos"][:2] 
                walls = obs["cube_positions"]
                
                # Add table blocker
                table_blocker = []
                for dx in np.linspace(-0.5, 0.5, 5):
                    for dy in np.linspace(-0.5, 0.5, 5):
                        table_blocker.append([0.0 + dx, 0.0 + dy])
                walls_with_table = np.vstack([walls, table_blocker])
                
                self.path = self.planner.plan(start_pos, goal_pos, walls_with_table)
                self.path_idx = 0
                
                if self.path:
                    print(f"Plan success. Waypoints: {len(self.path)}")
                    for i in range(len(self.path)-1):
                        p.addUserDebugLine([self.path[i][0], self.path[i][1], 0.05], 
                                           [self.path[i+1][0], self.path[i+1][1], 0.05], 
                                           [0, 1, 0], 3, 0)
                else:
                    print("A* failed. Stopping.")
                    self.state = State.DONE
                    return self.current_action.copy()
            
            if self.path_idx < len(self.path):
                if not hasattr(self, 'sub_state'): self.sub_state = 0
                if self.sub_state == 0:
                    waypoint = self.path[self.path_idx]
                    
                    target_base_x = waypoint[0] + 2.0
                    target_base_y = waypoint[1]
                    target_base_theta = 0.0 
                    
                    target_base = [target_base_x, target_base_y, target_base_theta]
                    
                    # Keep folded pose
                    target_arm = [0, -1.45, 0, -0.5, 0, -1.5, 0]
                    target_torso = 0.20
                    self.start_smooth_move(current_qpos, target_base, target_torso, target_arm, steps=10)
                    self.sub_state = 1
                elif self.sub_state == 1:
                    is_moving = self.step_smooth_move()
                    self.control_gripper(0.0)
                    if not is_moving:
                        self.path_idx += 1
                        self.sub_state = 0 
            else:
                if self.wait_timer == 0:
                    print("Goal reached. Task finished.")
                    self.state = State.DONE
                    self.wait_timer = 1

        return self.current_action.copy()

    # Generate grasp pose using PCA on object point cloud
    def generate_grasp(self, pc, normals):
        num_points = pc.shape[0]
        object_center = np.mean(pc, axis=0)
        centered_pc = pc - object_center
        cov_matrix = np.cov(centered_pc.T)
        vals, vecs = np.linalg.eig(cov_matrix)
        sort_indices = np.argsort(vals)[::-1]
        primary_axis = vecs[:, sort_indices[0]] 
        is_elongated = vals[sort_indices[0]] > 1.5 * vals[sort_indices[1]]
        
        best_grasp = None
        max_score = -float('inf') 

        for _ in range(1000): 
            i = np.random.randint(num_points)
            j = np.random.randint(num_points)
            p1, n1 = pc[i], normals[i]
            p2, n2 = pc[j], normals[j]
            dist = np.linalg.norm(p1 - p2)
            if dist > 0.10 or dist < 0.005: continue
            if np.dot(n1, n2) > -0.6: continue 
            closing_dir = p2 - p1
            closing_dir /= np.linalg.norm(closing_dir)
            if is_elongated and np.abs(np.dot(closing_dir, primary_axis)) > 0.6: continue
            grasp_center = (p1 + p2) / 2
            score = -np.dot(n1, n2) - 15.0 * np.linalg.norm(grasp_center - object_center)
            
            if score > max_score:
                max_score = score
                approach_dir = np.array([0, 0, -1]) 
                side_dir = np.cross(approach_dir, closing_dir)
                if np.linalg.norm(side_dir) < 0.01: continue
                side_dir /= np.linalg.norm(side_dir)
                real_closing_dir = np.cross(side_dir, approach_dir)
                rot_mat = np.eye(3)
                rot_mat[:, 0] = approach_dir
                rot_mat[:, 1] = real_closing_dir
                rot_mat[:, 2] = side_dir
                target_orn = self.matrix_to_quaternion(rot_mat)
                wrist_offset = 0.015
                target_pos = grasp_center - approach_dir * wrist_offset
                best_grasp = (target_pos, target_orn)
        return best_grasp

    def matrix_to_quaternion(self, m):
        tr = m[0,0] + m[1,1] + m[2,2]
        if tr > 0:
            S = np.sqrt(tr+1.0) * 2
            qw = 0.25 * S
            qx = (m[2,1] - m[1,2]) / S
            qy = (m[0,2] - m[2,0]) / S
            qz = (m[1,0] - m[0,1]) / S
        elif (m[0,0] > m[1,1]) and (m[0,0] > m[2,2]):
            S = np.sqrt(1.0 + m[0,0] - m[1,1] - m[2,2]) * 2
            qw = (m[2,1] - m[1,2]) / S
            qx = 0.25 * S
            qy = (m[0,1] + m[1,0]) / S
            qz = (m[0,2] + m[2,0]) / S
        elif m[1,1] > m[2,2]:
            S = np.sqrt(1.0 + m[1,1] - m[0,0] - m[2,2]) * 2
            qw = (m[0,2] - m[2,0]) / S
            qx = (m[0,1] + m[1,0]) / S
            qy = 0.25 * S
            qz = (m[1,2] + m[2,1]) / S
        else:
            S = np.sqrt(1.0 + m[2,2] - m[0,0] - m[1,1]) * 2
            qw = (m[1,0] - m[0,1]) / S
            qx = (m[0,2] + m[2,0]) / S
            qy = (m[1,2] + m[2,1]) / S
            qz = 0.25 * S
        return [qx, qy, qz, qw]

    # Calculate IK. Base joints are locked to current value during manipulation.
    def solve_ik(self, target_pos, target_orn, current_qpos=None):
        ll = list(self.env.joint_lower)
        ul = list(self.env.joint_upper)
        jr = list(self.env.joint_ranges)
        rp = list(self.env.rest_poses)
        
        # Lock base during manipulation
        if self.state in [State.PRE_GRASP, State.GRASP_EXEC, State.LIFT]:
            if current_qpos is not None:
                current_base = current_qpos[self.idx_base]
                for i in range(3):
                    ll[i] = current_base[i] - 0.001
                    ul[i] = current_base[i] + 0.001
            else:
                current_base = self.current_action[self.idx_base]
                for i in range(3):
                    ll[i] = current_base[i] - 0.001
                    ul[i] = current_base[i] + 0.001
                
        joint_poses = p.calculateInverseKinematics(
            self.env.robot_id, self.gripper_link_idx, target_pos, target_orn,
            lowerLimits=ll, upperLimits=ul, jointRanges=jr, restPoses=rp,
            maxNumIterations=200, residualThreshold=1e-5
        )
        return joint_poses[0:3], joint_poses[3], joint_poses[6:13]

    def move_arm(self, joint_angles):
        self.current_action[self.idx_arm] = joint_angles
    
    def control_gripper(self, width):
        self.current_action[self.idx_gripper] = [width, width]