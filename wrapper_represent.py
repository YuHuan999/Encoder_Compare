import gymnasium as gym
import numpy as np

class RepresentationWrapper(gym.Wrapper):
    """
    把 env 的 canonical obs 转成不同 representation。
    - scheme: "gate_seq" | "3d_tensor" | "graph" | ...
    - expose_mask: 是否把 env 的 action_mask 搬进 obs（推荐 True，但仍然是 env 的 mask）
    
    3D-Tensor 方案说明（方案1）：
    ─────────────────────────────
    与 Patel/Kundu 的 "(N+3)×N slice" 的关键区别：
    - 方案1（本实现）：**按"动作序列 token"展开时间轴**，每个 token 占一个 t，
      表达"第 t 步做了什么 gate，在什么 qubit/role 上"。更贴合 env 的
      一步一个 action_id 的设计。
    - Patel/Kundu 类方案：通常按"电路 depth layer / moment"构 slice，并把
      CNOT 的 control/target 行 + 多种 1q gate 行拼成 (N+N1q)×N 的二维面，
      再堆成 Dmax 的 3D；它更偏"并行层/拓扑布局"的结构化电路描述。
    """
    def __init__(self, env, scheme: str, expose_mask: bool = True):
        super().__init__(env)
        self.scheme = scheme  ## "gate_seq" | "2d_grid" | "3d_tensor" | "graph"
        self.expose_mask = expose_mask
        
        if self.scheme == "gate_seq":
            # 你需要根据 scheme 设置 observation_space
            # 这里先用最通用的 Dict，state 的空间你自己按 scheme 填
            spaces = {"state": env.observation_space}  # 先占位：gate_seq
            if expose_mask:
                spaces["action_mask"] = gym.spaces.MultiBinary(env.action_space.n)
            self.observation_space = gym.spaces.Dict(spaces)
        
        elif self.scheme == "3d_tensor":
            # ========== 3D-Tensor scheme 初始化 ==========
            # 1) 获取环境参数
            self.n_qubits = getattr(env, "n_qubits", None) or getattr(env, "max_qubits", None)
            if self.n_qubits is None:
                raise ValueError("env 必须提供 n_qubits 或 max_qubits 属性")
            
            self.max_gates = getattr(env, "max_gates", None)
            if self.max_gates is None:
                # 尝试从 observation_space 推断
                if hasattr(env, "observation_space"):
                    obs_space = env.observation_space
                    if isinstance(obs_space, gym.spaces.Dict) and "state" in obs_space.spaces:
                        self.max_gates = obs_space["state"].shape[0]
                    elif hasattr(obs_space, "shape"):
                        self.max_gates = obs_space.shape[0]
            if self.max_gates is None:
                raise ValueError("无法推断 max_gates，env 需提供 max_gates 属性或 observation_space")
            
            # 2) 获取单量子比特门列表
            self.single_gates = getattr(env, "single_gates", None)
            if self.single_gates is None:
                # 从 env.gates 中去掉 CNOT
                all_gates = getattr(env, "gates", None)
                if all_gates is None:
                    raise ValueError("env 必须提供 single_gates 或 gates 属性")
                self.single_gates = [g for g in all_gates if g != "CNOT"]
            
            # 3) 构建 channel 映射
            # channels: [单比特门...] + [CNOT_control, CNOT_target]
            self.channel_names = list(self.single_gates) + ["CNOT_control", "CNOT_target"]
            self.channel_index = {name: idx for idx, name in enumerate(self.channel_names)}
            self.n_channels = len(self.channel_names)
            
            # 4) 设置 observation_space
            state_space = gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.max_gates, self.n_qubits, self.n_channels),
                dtype=np.float32,
            )
            spaces = {"state": state_space}
            if expose_mask:
                spaces["action_mask"] = gym.spaces.MultiBinary(env.action_space.n)
            self.observation_space = gym.spaces.Dict(spaces)

        elif self.scheme == "2d_grid":
            self.flatten = True
            # ========== 2D Grid scheme 初始化 ==========
            # 1) 获取环境参数
            self.n_qubits = getattr(env, "n_qubits", None) or getattr(env, "max_qubits", None)
            if self.n_qubits is None:
                raise ValueError("env 必须提供 n_qubits 或 max_qubits 属性")
            
            self.max_gates = getattr(env, "max_gates", None)
            if self.max_gates is None:
                # 尝试从 observation_space 推断
                if hasattr(env, "observation_space"):
                    obs_space = env.observation_space
                    if isinstance(obs_space, gym.spaces.Dict) and "state" in obs_space.spaces:
                        self.max_gates = obs_space["state"].shape[0]
                    elif hasattr(obs_space, "shape"):
                        self.max_gates = obs_space.shape[0]
            if self.max_gates is None:
                raise ValueError("无法推断 max_gates，env 需提供 max_gates 属性或 observation_space")
            
            # 2) 设置 padding 值和门 ID 映射
            self.PAD_Q = self.n_qubits  # sentinel value for padding
            self.oneq_gate_ids = {"H": 1, "X": 2, "Y": 3, "Z": 4, "T": 5}
            
            # 3) 设置 observation_space
            grid_space = gym.spaces.Box(
                low=0.0,
                high=float(max(self.PAD_Q, 5)),
                shape=(4, self.max_gates),
                dtype=np.float32,
            )
            spaces = {"state": grid_space}
            if expose_mask:
                spaces["action_mask"] = gym.spaces.MultiBinary(env.action_space.n)
            self.observation_space = gym.spaces.Dict(spaces)

        elif self.scheme == "graph":
            # ========== Graph (DAG) scheme 初始化 (GSQAS-style) ==========
            # 1) 获取环境参数
            self.n_qubits = getattr(env, "n_qubits", None) or getattr(env, "max_qubits", None)
            if self.n_qubits is None:
                raise ValueError("env 必须提供 n_qubits 或 max_qubits 属性")
            
            self.max_gates = getattr(env, "max_gates", None)
            if self.max_gates is None:
                # 尝试从 observation_space 推断
                if hasattr(env, "observation_space"):
                    obs_space = env.observation_space
                    if isinstance(obs_space, gym.spaces.Dict) and "state" in obs_space.spaces:
                        self.max_gates = obs_space["state"].shape[0]
                    elif hasattr(obs_space, "shape"):
                        self.max_gates = obs_space.shape[0]
            if self.max_gates is None:
                raise ValueError("无法推断 max_gates，env 需提供 max_gates 属性或 observation_space")
            
            # 2) 固定的 gate types（包括 START/END）
            self.graph_gate_types = ["H", "X", "Y", "Z", "T", "CNOT", "START", "END"]
            self.graph_gate_to_idx = {g: i for i, g in enumerate(self.graph_gate_types)}
            self.graph_K = 8  # gate type one-hot 维度
            
            # 3) 节点特征维度：K + 2*N (gate_type one-hot + control_mask + target_mask)
            self.graph_F = self.graph_K + 2 * self.n_qubits
            
            # 4) 最大节点数：max_gates + 2 (START + END)
            self.graph_Vmax = self.max_gates + 2
            
            # 5) 计算 state 向量的总维度
            # X_pad: (Vmax, F) -> Vmax * F
            # A_pad: (Vmax, Vmax) -> Vmax * Vmax
            # node_mask: (Vmax,) -> Vmax
            self.graph_state_dim = (
                self.graph_Vmax * self.graph_F +      # X_pad flattened
                self.graph_Vmax * self.graph_Vmax +   # A_pad flattened
                self.graph_Vmax                        # node_mask
            )
            
            # 6) 设置 observation_space
            state_space = gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.graph_state_dim,),
                dtype=np.float32,
            )
            spaces = {"state": state_space}
            if expose_mask:
                spaces["action_mask"] = gym.spaces.MultiBinary(env.action_space.n)
            self.observation_space = gym.spaces.Dict(spaces)

    def _to_representation(self, canonical_obs, info):
        """canonical_obs -> rep_state"""
        # canonical_obs 可能是 dict({"state": ..., "action_mask": ...}) 或原始数组
        base_state = canonical_obs["state"] if isinstance(canonical_obs, dict) and "state" in canonical_obs else canonical_obs
        if self.scheme == "gate_seq":
            return base_state

        elif self.scheme == "2d_grid":
            if self.flatten:
                grid = self._build_2d_grid(canonical_obs, info)
                return grid.flatten()
            else:
                return self._build_2d_grid(canonical_obs, info)

        

        elif self.scheme == "3d_tensor":
            # 示例：你自己定义 encode 规则
            return self._build_3d_tensor(canonical_obs, info)

        elif self.scheme == "graph":
            # 示例：返回你 GNN 需要的数据结构（adj/node_feat/edge_index等）
            return self._build_graph(canonical_obs, info)

        else:
            raise ValueError(f"Unknown scheme: {self.scheme}")

    def reset(self, **kwargs):
        canonical_obs, info = self.env.reset(**kwargs)

        state = self._to_representation(canonical_obs, info)
        if self.expose_mask:
            mask = info.get("action_mask", None)
            if mask is None:
                raise KeyError("env must provide info['action_mask'] when expose_mask=True")
            obs = {"state": state, "action_mask": mask.astype(np.int8)}
        else:
            obs = {"state": state}

        return obs, info

    def step(self, action):
        canonical_obs, reward, terminated, truncated, info = self.env.step(action)

        state = self._to_representation(canonical_obs, info)
        if self.expose_mask:
            mask = info.get("action_mask", None)
            if mask is None:
                raise KeyError("env must provide info['action_mask'] when expose_mask=True")
            obs = {"state": state, "action_mask": mask.astype(np.int8)}
        else:
            obs = {"state": state}

        return obs, reward, terminated, truncated, info

    # 下面几个你按你的编码方式实现
    def _build_2d_grid(self, canonical_obs, info):
        """
        将 canonical obs（action_id 序列，padding=-1）转换为 2D Grid 表示。
        
        输出 shape: (4, max_gates)
            行 0: cnot_control
            行 1: cnot_target
            行 2: oneq_target（单比特门作用 qubit）
            行 3: oneq_gate_id（单比特门类型 ID）
        
        编码规则：
            - CNOT(control=c, target=q)：grid[0,t]=c, grid[1,t]=q, grid[2,t]=PAD_Q, grid[3,t]=0
            - 单比特门 gate∈{H,X,Y,Z,T} 作用在 qubit=q：grid[0,t]=PAD_Q, grid[1,t]=PAD_Q, grid[2,t]=q, grid[3,t]=gate_id
            - padding=-1：grid[:,t] = (PAD_Q, PAD_Q, PAD_Q, 0)
        """
        # 提取 base state（action_id 序列）
        if isinstance(canonical_obs, dict) and "state" in canonical_obs:
            base_state = canonical_obs["state"]
        else:
            base_state = canonical_obs
        
        L = self.max_gates
        PAD_Q = self.PAD_Q
        
        # 初始化 grid，填充 padding 默认值
        grid = np.empty((4, L), dtype=np.float32)
        grid[0, :] = PAD_Q  # cnot_control
        grid[1, :] = PAD_Q  # cnot_target
        grid[2, :] = PAD_Q  # oneq_target
        grid[3, :] = 0      # oneq_gate_id
        
        # 获取 env 的 actions 映射表
        actions = getattr(self.env, "actions", None)
        if actions is None:
            actions = getattr(self.env.unwrapped, "actions", None)
        if actions is None:
            raise ValueError("无法获取 env.actions，请确保 env 提供 actions 属性")
        
        for t in range(L):
            aid = int(base_state[t])
            if aid < 0:
                # padding，保持默认值
                continue
            
            if aid >= len(actions):
                raise ValueError(
                    f"action_id={aid} 超出 env.actions 范围 [0, {len(actions)-1}]。"
                    f"请检查 state 与 action mapping 是否一致。"
                )
            
            a = actions[aid]
            g = a["gate"]
            
            if g == "CNOT":
                # 双量子比特门
                c = a.get("control", None)
                q = a.get("target", None)
                
                if c is None or q is None:
                    raise ValueError(
                        f"CNOT 门（action_id={aid}）缺少 control 或 target。"
                        f"action={a}"
                    )
                
                if not (0 <= c < self.n_qubits):
                    raise ValueError(
                        f"CNOT 门（action_id={aid}）control={c} 超出范围 [0, {self.n_qubits-1}]"
                    )
                if not (0 <= q < self.n_qubits):
                    raise ValueError(
                        f"CNOT 门（action_id={aid}）target={q} 超出范围 [0, {self.n_qubits-1}]"
                    )
                if c == q:
                    raise ValueError(
                        f"CNOT 门（action_id={aid}）control={c} 和 target={q} 相同。"
                    )
                    
                grid[0, t] = c  # cnot_control
                grid[1, t] = q  # cnot_target
                # grid[2,t] 和 grid[3,t] 保持 padding 默认值
            
            else:
                # 单量子比特门
                q = a.get("target", None)
                
                if q is None:
                    raise ValueError(
                        f"单比特门（action_id={aid}, gate={g}）缺少 target。"
                        f"action={a}"
                    )
                
                if not (0 <= q < self.n_qubits):
                    raise ValueError(
                        f"单比特门（action_id={aid}, gate={g}）target={q} 超出范围 [0, {self.n_qubits-1}]"
                    )
                
                if g not in self.oneq_gate_ids:
                    raise ValueError(
                        f"未知门类型 '{g}'（action_id={aid}）。"
                        f"当前支持的单比特门: {list(self.oneq_gate_ids.keys())}。"
                    )
                
                gid = self.oneq_gate_ids[g]
                # grid[0,t] 和 grid[1,t] 保持 padding 默认值
                grid[2, t] = q    # oneq_target
                grid[3, t] = gid  # oneq_gate_id
        
        return grid

    def _build_3d_tensor(self, canonical_obs, info):
        """
        将 canonical obs（action_id 序列，padding=-1）转换为 3D tensor。
        
        输出 shape: (D, N, C)
            D = self.max_gates（时间步/token 维度）
            N = self.n_qubits（量子比特维度）
            C = len(single_gates) + 2（channel 维度：各单比特门 + CNOT_control + CNOT_target）
        
        编码规则（binary 0/1）：
            - 单比特门 gate∈{H,X,Y,Z,T} 作用在 qubit=q：tensor[t, q, ch(gate)] = 1
            - CNOT(control=c, target=q)：tensor[t, c, ch("CNOT_control")] = 1
                                          tensor[t, q, ch("CNOT_target")] = 1
            - padding=-1 或超过 episode 长度：该 t 全 0
        """
        # 提取 base state（action_id 序列）
        if isinstance(canonical_obs, dict) and "state" in canonical_obs:
            base_state = canonical_obs["state"]
        else:
            base_state = canonical_obs
        
        D = self.max_gates
        N = self.n_qubits
        C = self.n_channels
        
        # 初始化全 0 tensor
        x = np.zeros((D, N, C), dtype=np.float32)
        
        # 获取 env 的 actions 映射表
        actions = self.env.actions
        
        for t in range(D):
            aid = int(base_state[t])
            if aid < 0:
                # padding，保持全 0
                continue
            
            if aid >= len(actions):
                raise ValueError(
                    f"action_id={aid} 超出 env.actions 范围 [0, {len(actions)-1}]。"
                    f"请检查 state 与 action mapping 是否一致。"
                )
            
            a = actions[aid]
            g = a["gate"]
            
            if g == "CNOT":
                # 双量子比特门：标记 control 和 target
                c = a["control"]
                q = a["target"]
                
                if c is None or q is None:
                    raise ValueError(
                        f"CNOT 门（action_id={aid}）缺少 control 或 target。"
                        f"action={a}"
                    )
                
                ctrl_ch = self.channel_index.get("CNOT_control")
                tgt_ch = self.channel_index.get("CNOT_target")
                
                if ctrl_ch is None or tgt_ch is None:
                    raise ValueError(
                        "channel_index 中缺少 'CNOT_control' 或 'CNOT_target'。"
                        f"当前 channel_names={self.channel_names}"
                    )
                
                x[t, c, ctrl_ch] = 1.0
                x[t, q, tgt_ch] = 1.0
            
            else:
                # 单量子比特门
                q = a["target"]
                
                if g not in self.channel_index:
                    raise ValueError(
                        f"未知门类型 '{g}'（action_id={aid}）。"
                        f"当前支持的单比特门: {self.single_gates}。"
                        f"请检查 env.single_gates 是否与 action mapping 一致。"
                    )
                
                ch = self.channel_index[g]
                x[t, q, ch] = 1.0
        
        return x

    def _build_graph(self, canonical_obs, info):
        """
        将 canonical obs（action_id 序列，padding=-1）转换为 Graph (DAG) 表示。
        
        输出：flat state_vec，shape = (graph_state_dim,)，dtype = float32
        
        内部结构（拼接）：
            - X_pad:     节点特征矩阵 (Vmax, F) -> flatten
            - A_pad:     邻接矩阵 (Vmax, Vmax) -> flatten
            - node_mask: 有效节点 mask (Vmax,)
        
        节点顺序：[START] + gates_in_prefix + [END]
        
        节点特征 F = K + 2*N：
            - gate type one-hot (K=8): H,X,Y,Z,T,CNOT,START,END
            - control_mask (N): CNOT 的 control qubit 位置
            - target_mask (N): 单比特门的 target 或 CNOT 的 target
        
        边：按每条 qubit 线上的时序依赖连 DAG（last_touch 方式）
        """
        # 提取 base state（action_id 序列）
        if isinstance(canonical_obs, dict) and "state" in canonical_obs:
            base_state = canonical_obs["state"]
        else:
            base_state = canonical_obs
        
        N = self.n_qubits
        K = self.graph_K
        F = self.graph_F
        Vmax = self.graph_Vmax
        
        # 获取有效的 action_ids（非 padding）
        valid_aids = [int(aid) for aid in base_state if int(aid) >= 0]
        L = len(valid_aids)  # 有效 gate 数
        V = L + 2            # 总节点数（含 START/END）
        
        # 获取 env 的 actions 映射表
        actions = getattr(self.env, "actions", None)
        if actions is None:
            actions = getattr(self.env.unwrapped, "actions", None)
        if actions is None:
            raise ValueError("无法获取 env.actions，请确保 env 提供 actions 属性")
        
        # 初始化
        X_pad = np.zeros((Vmax, F), dtype=np.float32)
        A_pad = np.zeros((Vmax, Vmax), dtype=np.float32)
        node_mask = np.zeros((Vmax,), dtype=np.float32)
        
        # 节点索引
        start_idx = 0
        end_idx = V - 1  # L + 1
        
        # ===== 1) 填充节点特征 =====
        
        # START 节点（idx=0）
        X_pad[start_idx, self.graph_gate_to_idx["START"]] = 1.0
        node_mask[start_idx] = 1.0
        
        # END 节点（idx=V-1）
        X_pad[end_idx, self.graph_gate_to_idx["END"]] = 1.0
        node_mask[end_idx] = 1.0
        
        # Gate 节点（idx=1..L）
        for i, aid in enumerate(valid_aids):
            node_idx = i + 1  # gate 节点从 idx=1 开始
            
            if aid >= len(actions):
                raise ValueError(
                    f"action_id={aid} 超出 env.actions 范围 [0, {len(actions)-1}]"
                )
            
            a = actions[aid]
            g = a["gate"]
            target = a["target"]
            control = a.get("control", None)
            
            # gate type one-hot
            if g in self.graph_gate_to_idx:
                X_pad[node_idx, self.graph_gate_to_idx[g]] = 1.0
            else:
                raise ValueError(f"未知门类型 '{g}'，支持的类型: {self.graph_gate_types}")
            
            # qubit masks
            if g == "CNOT":
                # CNOT: control_mask[control]=1, target_mask[target]=1
                if control is not None:
                    X_pad[node_idx, K + control] = 1.0           # control_mask
                if target is not None:
                    X_pad[node_idx, K + N + target] = 1.0        # target_mask
            else:
                # 单比特门：只有 target_mask[target]=1
                if target is not None:
                    X_pad[node_idx, K + N + target] = 1.0        # target_mask
            
            node_mask[node_idx] = 1.0
        
        # ===== 2) 构建边（邻接矩阵）=====
        # 按每条 qubit 线上的时序依赖连 DAG
        
        # last_touch[q] = 上一个访问 qubit q 的节点 idx
        last_touch = {q: start_idx for q in range(N)}
        
        # 对每个 gate 节点
        for i, aid in enumerate(valid_aids):
            node_idx = i + 1
            
            a = actions[aid]
            g = a["gate"]
            target = a["target"]
            control = a.get("control", None)
            
            # 找该 gate 涉及的 qubits
            if g == "CNOT":
                involved_qubits = []
                if control is not None:
                    involved_qubits.append(control)
                if target is not None:
                    involved_qubits.append(target)
            else:
                involved_qubits = [target] if target is not None else []
            
            # 对每个涉及的 qubit，加边 last_touch[q] -> node_idx
            for q in involved_qubits:
                prev_idx = last_touch[q]
                if prev_idx != node_idx:  # 不加自环
                    A_pad[prev_idx, node_idx] = 1.0
                last_touch[q] = node_idx
        
        # 最后对每个 qubit，加边 last_touch[q] -> end_idx
        for q in range(N):
            prev_idx = last_touch[q]
            if prev_idx != end_idx:  # 不加自环
                A_pad[prev_idx, end_idx] = 1.0
        
        # ===== 3) 拼接成 flat state_vec =====
        state_vec = np.concatenate([
            X_pad.flatten(),
            A_pad.flatten(),
            node_mask
        ]).astype(np.float32)
        
        return state_vec

    def unpack_graph_state(self, state_vec):
        """
        将 flat state_vec 解包为 (X, A, node_mask)。
        
        Args:
            state_vec: shape = (graph_state_dim,), dtype = float32
        
        Returns:
            X:         节点特征矩阵, shape = (Vmax, F)
            A:         邻接矩阵, shape = (Vmax, Vmax)
            node_mask: 有效节点 mask, shape = (Vmax,)
        """
        if self.scheme != "graph":
            raise ValueError("unpack_graph_state 仅适用于 scheme='graph'")
        
        Vmax = self.graph_Vmax
        F = self.graph_F
        
        # 计算切分点
        x_size = Vmax * F
        a_size = Vmax * Vmax
        
        # 切片并 reshape
        X = state_vec[:x_size].reshape(Vmax, F)
        A = state_vec[x_size:x_size + a_size].reshape(Vmax, Vmax)
        node_mask = state_vec[x_size + a_size:]
        
        return X, A, node_mask


