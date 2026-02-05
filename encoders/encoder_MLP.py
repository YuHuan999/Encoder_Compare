import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_activation(name: str) -> nn.Module:
    name = (name or "relu").lower()
    if name in ("relu",):
        return nn.ReLU()
    if name in ("silu", "swish"):
        return nn.SiLU()
    if name in ("gelu",):
        return nn.GELU()
    if name in ("tanh",):
        return nn.Tanh()
    if name in ("leaky_relu", "lrelu"):
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(f"Unknown activation: {name}")


class Encoder_MLP(nn.Module):
    """
    纯 MLP encoder（对标 CNN encoder）:
    gate_seq(token ids, padding=-1) -> one-hot(含 PAD 类) -> flatten -> MLP -> [B, out_dim]

    你的旧版是固定的 2 层 MLP + ReLU（hid=256 写死结构），这里只是把它参数化，便于 HPO 批量生成。
    """
    def __init__(
        self,
        actions,
        max_gates: int,
        hid: int = 256,
        *,
        out_dim: int | None = None,
        depth: int = 2,
        hidden_dims: list[int] | None = None,
        act: str = "relu",
        use_ln: bool = False,
        dropout: float = 0.0,
        input_dropout: float = 0.0,
    ):
        super().__init__()
        self.actions = actions
        self.max_gates = int(max_gates)

        # one-hot vocab size: A + 1(PAD)
        self.V = len(self.actions) + 1
        in_dim = self.max_gates * self.V

        out_dim = int(out_dim) if out_dim is not None else int(hid)
        self.out_dim = out_dim

        # ---- hidden dims 生成规则 ----
        # 1) 如果显式给 hidden_dims，就用它
        # 2) 否则按 depth 生成 [hid]*depth
        if hidden_dims is None:
            depth = int(depth)
            if depth < 1:
                raise ValueError("depth must be >= 1")
            hidden_dims = [int(hid)] * depth
        else:
            hidden_dims = [int(x) for x in hidden_dims]
            if len(hidden_dims) < 1:
                raise ValueError("hidden_dims must be non-empty")

        act_layer = _make_activation(act)
        do = float(dropout)
        in_do = float(input_dropout)

        layers: list[nn.Module] = []
        if in_do > 0:
            layers.append(nn.Dropout(p=in_do))

        # MLP: in_dim -> hidden_dims... -> out_dim
        dims = [in_dim] + hidden_dims + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))

            is_last = (i == len(dims) - 2)
            if not is_last:
                if use_ln:
                    layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(act_layer.__class__())  # 新实例，避免共享状态
                if do > 0:
                    layers.append(nn.Dropout(p=do))

        self.mlp = nn.Sequential(*layers)

    @property
    def num_params(self) -> int:
        """返回可训练参数总数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_cfg(cls, *, actions, max_gates: int, cfg: dict):
        """
        让 train.py 里直接传 net_cfg，就能构造 encoder。

        例子：
        net_cfg = {
          "hid": 256,
          "depth": 2,
          "act": "silu",
          "use_ln": True,
          "dropout": 0.1,
          "out_dim": 256,
          # 或者显式指定:
          # "hidden_dims": [256, 256, 256]
        }
        """
        cfg = dict(cfg or {})
        return cls(
            actions=actions,
            max_gates=max_gates,
            hid=int(cfg.get("hid", 256)),
            out_dim=cfg.get("out_dim", None),
            depth=int(cfg.get("depth", 2)),
            hidden_dims=cfg.get("hidden_dims", None),
            act=str(cfg.get("act", "relu")),
            use_ln=bool(cfg.get("use_ln", False)),
            dropout=float(cfg.get("dropout", 0.0)),
            input_dropout=float(cfg.get("input_dropout", 0.0)),
        )

    def forward(self, gate_seq) -> torch.Tensor:
        # 兼容 obs=dict 的情况：Encoder_MLP(obs) 也能工作
        if isinstance(gate_seq, dict) and "state" in gate_seq:
            gate_seq = gate_seq["state"]

        onehot = self.gate_seq_to_onehot(
            gate_seq,
            actions=self.actions,
            max_gates=self.max_gates,
            device=next(self.parameters()).device,
            dtype=torch.float32,
        )
        feat = onehot.flatten(1)          # [B, Tmax*(Amax+1)]
        return self.mlp(feat)             # [B, out_dim]

    @staticmethod
    def gate_seq_to_onehot(
        gate_seq,
        actions,
        max_gates: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        根据 actions（动作表）生成 one-hot 编码，包含 padding 类。

        Args:
            gate_seq: [T] or [B,T] 的 action_id 序列，padding=-1
                    合法 action_id 必须在 [0, len(actions)-1]
            actions:   create_action_mapping(...) 生成的动作表(list)，len(actions)=A
            max_gates: 若提供则 pad/截断到该长度
            device:    输出设备
            dtype:     输出类型（默认 float32）

        Returns:
            onehot: [B, T, V]，其中 V = A + 1，最后一类是 PAD
        """
        A = len(actions)      # 动作数
        pad_id = A            # padding 的类别 id
        V = A + 1             # one-hot 维度（含 padding）

        # numpy -> torch
        if isinstance(gate_seq, np.ndarray):
            gate_seq = torch.from_numpy(gate_seq)

        # [T] -> [1,T]
        if gate_seq.dim() == 1:
            gate_seq = gate_seq.unsqueeze(0)

        # pad / truncate 到 max_gates
        if max_gates is not None:
            T = gate_seq.size(1)
            if T < max_gates:
                pad = gate_seq.new_full((gate_seq.size(0), max_gates - T), -1)
                gate_seq = torch.cat([gate_seq, pad], dim=1)
            elif T > max_gates:
                gate_seq = gate_seq[:, :max_gates]

        # device
        if device is None:
            device = gate_seq.device
        gate_seq = gate_seq.to(device)

        # -1 -> pad_id
        x = torch.where(gate_seq < 0, torch.full_like(gate_seq, pad_id), gate_seq).long()

        # 安全检查：避免出现越界 action_id
        if torch.any((x != pad_id) & ((x < 0) | (x >= A))):
            bad = x[(x != pad_id) & ((x < 0) | (x >= A))][:10].detach().cpu().tolist()
            raise ValueError(
                f"Found out-of-range action ids (expect 0..{A-1} or -1 padding). Examples: {bad}"
            )

        onehot = F.one_hot(x, num_classes=V).to(dtype=dtype)  # [B,T,V]
        return onehot


def build_encoder_mlp(*, actions, max_gates: int, net_cfg: dict | None = None) -> Encoder_MLP:
    """更偏工程化的工厂函数：train.py 里一行就能构造。"""
    return Encoder_MLP.from_cfg(actions=actions, max_gates=max_gates, cfg=net_cfg or {})


# ============================================================================
# Encoder_MLP_2DGridFlat: 用于 scheme="2d_grid" 的 MLP encoder
# 输入: (4 * max_gates,) 的 flatten 向量，再走 MLP
# ============================================================================

class Encoder_MLP_2DGridFlat(nn.Module):
    """
    用于 2d_grid scheme 的 MLP encoder:
    输入: (4 * max_gates,) 的 flatten 向量（已由 RepresentationWrapper 展平）
    输出: [B, out_dim] 的特征向量
    
    2d_grid 表示格式（4 行 × max_gates 列）:
        - 行 0: cnot_control
        - 行 1: cnot_target
        - 行 2: oneq_target（单比特门作用 qubit）
        - 行 3: oneq_gate_id（单比特门类型 ID）
    
    Args:
        in_dim: 输入维度 = 4 * max_gates
        max_gates: 最大门数
        hid: 隐藏层维度
        out_dim: 输出维度（默认与 hid 相同）
        depth: MLP 深度（隐藏层数）
        hidden_dims: 可选，显式指定每层隐藏维度
        act: 激活函数 ("relu", "silu", "gelu", "tanh")
        use_ln: 是否使用 LayerNorm
        dropout: 隐藏层 dropout 比率
        input_dropout: 输入 dropout 比率
    """
    
    def __init__(
        self,
        in_dim: int,
        max_gates: int,
        hid: int = 256,
        *,
        out_dim: int | None = None,
        depth: int = 2,
        hidden_dims: list[int] | None = None,
        act: str = "silu",
        use_ln: bool = True,
        dropout: float = 0.0,
        input_dropout: float = 0.0,
    ):
        super().__init__()
        self.max_gates = int(max_gates)
        self.in_dim = int(in_dim)
        
        out_dim = int(out_dim) if out_dim is not None else int(hid)
        self.out_dim = out_dim
        
        # ---- hidden dims 生成规则 ----
        if hidden_dims is None:
            depth = int(depth)
            if depth < 1:
                raise ValueError("depth must be >= 1")
            hidden_dims = [int(hid)] * depth
        else:
            hidden_dims = [int(x) for x in hidden_dims]
            if len(hidden_dims) < 1:
                raise ValueError("hidden_dims must be non-empty")
        
        act_layer = _make_activation(act)
        do = float(dropout)
        in_do = float(input_dropout)
        
        layers: list[nn.Module] = []
        if in_do > 0:
            layers.append(nn.Dropout(p=in_do))
        
        # MLP: in_dim -> hidden_dims... -> out_dim
        dims = [self.in_dim] + hidden_dims + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            
            is_last = (i == len(dims) - 2)
            if not is_last:
                if use_ln:
                    layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(act_layer.__class__())  # 新实例，避免共享状态
                if do > 0:
                    layers.append(nn.Dropout(p=do))
        
        self.mlp = nn.Sequential(*layers)
    
    @property
    def num_params(self) -> int:
        """返回可训练参数总数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @classmethod
    def from_cfg(cls, *, actions, max_gates: int, cfg: dict):
        """
        工厂方法：从 max_gates 和 cfg 构造 encoder。
        
        Args:
            actions: 动作列表（这里不使用，仅为接口统一）
            max_gates: 最大门数
            cfg: 网络配置字典
        """
        cfg = dict(cfg or {})
        
        # 2d_grid 的输入维度 = 4 * max_gates
        in_dim = 4 * max_gates
        
        return cls(
            in_dim=in_dim,
            max_gates=max_gates,
            hid=int(cfg.get("hid", 256)),
            out_dim=cfg.get("out_dim", None),
            depth=int(cfg.get("depth", 2)),
            hidden_dims=cfg.get("hidden_dims", None),
            act=str(cfg.get("act", "silu")),
            use_ln=bool(cfg.get("use_ln", True)),
            dropout=float(cfg.get("dropout", 0.0)),
            input_dropout=float(cfg.get("input_dropout", 0.0)),
        )
    
    def forward(self, x) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            x: 输入，可以是:
               - Tensor: shape (4*max_gates,) 或 (B, 4*max_gates)
               - dict: obs dict，取 obs["state"]
        
        Returns:
            feat: [B, out_dim] 特征向量
        """
        # 兼容 obs=dict 的情况
        if isinstance(x, dict) and "state" in x:
            x = x["state"]
        
        # numpy -> torch
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        
        # 转换为 float32
        x = x.float()
        
        # 形状兼容处理
        if x.dim() == 1:
            # (4*max_gates,) -> (B=1, 4*max_gates)
            x = x.unsqueeze(0)
        elif x.dim() != 2:
            raise ValueError(f"输入维度必须是 1 或 2，当前: {x.dim()}, shape: {x.shape}")
        
        # 移动到正确设备
        device = next(self.parameters()).device
        x = x.to(device)
        
        # MLP 特征提取
        return self.mlp(x)


def build_encoder_mlp_2dflat(*, actions, max_gates: int, net_cfg: dict | None = None) -> Encoder_MLP_2DGridFlat:
    """
    工厂函数：构建 Encoder_MLP_2DGridFlat 实例。
    
    用于 scheme="2d_grid"，输入已经是 flatten 后的 (4*max_gates,) 向量。
    
    Args:
        actions: 动作列表（这里不使用，仅为接口统一）
        max_gates: 最大门数
        net_cfg: 网络配置字典
    
    Returns:
        Encoder_MLP_2DGridFlat 实例
    """
    return Encoder_MLP_2DGridFlat.from_cfg(actions=actions, max_gates=max_gates, cfg=net_cfg or {})


# ============================================================================
# Encoder_MLP_3DTensorFlat: 用于 scheme="3d_tensor" 的 MLP encoder
# 将 3D tensor (D, N, C) 按 D-N-C 顺序 flatten 成向量，再走 MLP
# ============================================================================

class Encoder_MLP_3DTensorFlat(nn.Module):
    """
    用于 3d_tensor scheme 的 MLP encoder:
    输入: (D, N, C) 或 (B, D, N, C) 的 3D tensor
    输出: [B, out_dim] 的特征向量
    
    处理流程:
    1. 输入形状兼容: 支持 Tensor 或 dict(obs) 输入
    2. 维度处理: (D,N,C) -> unsqueeze(0) -> (B=1,D,N,C)
    3. 按 D-N-C 顺序展平: flatten(start_dim=1) -> (B, D*N*C)
    4. MLP 特征提取: -> [B, out_dim]
    
    Args:
        in_dim: 输入维度 = D * N * C
        max_gates: D = 最大门数
        num_qubits: N = qubit 数
        num_channels: C = channel 数
        hid: 隐藏层维度
        out_dim: 输出维度（默认与 hid 相同）
        depth: MLP 深度（隐藏层数）
        hidden_dims: 可选，显式指定每层隐藏维度
        act: 激活函数 ("relu", "silu", "gelu", "tanh")
        use_ln: 是否使用 LayerNorm
        dropout: 隐藏层 dropout 比率
        input_dropout: 输入 dropout 比率
    """
    
    def __init__(
        self,
        in_dim: int,
        max_gates: int,
        num_qubits: int,
        num_channels: int,
        hid: int = 256,
        *,
        out_dim: int | None = None,
        depth: int = 2,
        hidden_dims: list[int] | None = None,
        act: str = "silu",
        use_ln: bool = True,
        dropout: float = 0.0,
        input_dropout: float = 0.0,
    ):
        super().__init__()
        self.max_gates = int(max_gates)
        self.num_qubits = int(num_qubits)
        self.num_channels = int(num_channels)
        self.in_dim = int(in_dim)
        
        out_dim = int(out_dim) if out_dim is not None else int(hid)
        self.out_dim = out_dim
        
        # ---- hidden dims 生成规则 ----
        if hidden_dims is None:
            depth = int(depth)
            if depth < 1:
                raise ValueError("depth must be >= 1")
            hidden_dims = [int(hid)] * depth
        else:
            hidden_dims = [int(x) for x in hidden_dims]
            if len(hidden_dims) < 1:
                raise ValueError("hidden_dims must be non-empty")
        
        act_layer = _make_activation(act)
        do = float(dropout)
        in_do = float(input_dropout)
        
        layers: list[nn.Module] = []
        if in_do > 0:
            layers.append(nn.Dropout(p=in_do))
        
        # MLP: in_dim -> hidden_dims... -> out_dim
        dims = [self.in_dim] + hidden_dims + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            
            is_last = (i == len(dims) - 2)
            if not is_last:
                if use_ln:
                    layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(act_layer.__class__())  # 新实例，避免共享状态
                if do > 0:
                    layers.append(nn.Dropout(p=do))
        
        self.mlp = nn.Sequential(*layers)
    
    @property
    def num_params(self) -> int:
        """返回可训练参数总数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @classmethod
    def from_cfg(cls, *, actions, max_gates: int, cfg: dict):
        """
        工厂方法：从 actions 和 cfg 构造 encoder。
        
        从 actions 推断 N (num_qubits) 和 C (num_channels):
        - N = 1 + max(action["target"], action.get("control", -1)) for all actions
        - C = (#unique 1q gate types) + 2 (for CNOT_control, CNOT_target channels)
        
        Args:
            actions: 动作列表（create_action_mapping 生成）
            max_gates: D = 最大门数
            cfg: 网络配置字典
        """
        cfg = dict(cfg or {})
        
        # 从 actions 推断 N 和 C
        num_qubits, num_channels = cls._infer_dimensions_from_actions(actions)
        in_dim = max_gates * num_qubits * num_channels
        
        return cls(
            in_dim=in_dim,
            max_gates=max_gates,
            num_qubits=num_qubits,
            num_channels=num_channels,
            hid=int(cfg.get("hid", 256)),
            out_dim=cfg.get("out_dim", None),
            depth=int(cfg.get("depth", 2)),
            hidden_dims=cfg.get("hidden_dims", None),
            act=str(cfg.get("act", "silu")),
            use_ln=bool(cfg.get("use_ln", True)),
            dropout=float(cfg.get("dropout", 0.0)),
            input_dropout=float(cfg.get("input_dropout", 0.0)),
        )
    
    @staticmethod
    def _infer_dimensions_from_actions(actions) -> tuple[int, int]:
        """
        从 actions 推断 num_qubits (N) 和 num_channels (C)。
        
        N = 1 + max(action["target"], action.get("control", -1)) for all actions
        C = (#unique 1q gate types) + 2
            - unique 1q gate types: gate != "CNOT" 的 gate 名集合大小
            - +2 是 CNOT_control 和 CNOT_target 两个 channel
        
        Returns:
            (num_qubits, num_channels)
        """
        max_qubit_idx = -1
        single_gate_types = set()
        
        for action in actions:
            if action is None:
                continue
            
            # 获取 target 和 control qubit indices
            target = action.get("target", None)
            control = action.get("control", None)
            
            if target is not None:
                max_qubit_idx = max(max_qubit_idx, target)
            if control is not None:
                max_qubit_idx = max(max_qubit_idx, control)
            
            # 统计单 qubit gate 类型
            gate = action.get("gate", None)
            if gate is not None and gate != "CNOT":
                single_gate_types.add(gate)
        
        num_qubits = max_qubit_idx + 1
        # C = (#unique 1q gate types) + 2 (CNOT_control, CNOT_target)
        num_channels = len(single_gate_types) + 2
        
        if num_qubits <= 0:
            raise ValueError(f"无法从 actions 推断 num_qubits，请检查 actions 格式")
        if num_channels <= 2:
            raise ValueError(f"无法从 actions 推断 num_channels，请检查 actions 格式")
        
        return num_qubits, num_channels
    
    def forward(self, x) -> torch.Tensor:
        """
        前向传播。
        
        Args:
            x: 输入，可以是:
               - Tensor: shape (D, N, C) 或 (B, D, N, C)
               - dict: obs dict，取 obs["state"]
        
        Returns:
            feat: [B, out_dim] 特征向量
        """
        # 兼容 obs=dict 的情况
        if isinstance(x, dict) and "state" in x:
            x = x["state"]
        
        # numpy -> torch
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        
        # 转换为 float32
        x = x.float()
        
        # 形状兼容处理
        if x.dim() == 3:
            # (D, N, C) -> (B=1, D, N, C)
            x = x.unsqueeze(0)
        elif x.dim() != 4:
            raise ValueError(f"输入维度必须是 3 或 4，当前: {x.dim()}, shape: {x.shape}")
        
        # 移动到正确设备
        device = next(self.parameters()).device
        x = x.to(device)
        
        # 按 D-N-C 顺序展平: (B, D, N, C) -> (B, D*N*C)
        # flatten(start_dim=1) 天然就是按 D-N-C 顺序
        feat = x.flatten(start_dim=1)
        
        # MLP 特征提取
        return self.mlp(feat)


def build_encoder_mlp_3dflat(*, actions, max_gates: int, net_cfg: dict | None = None) -> Encoder_MLP_3DTensorFlat:
    """
    工厂函数：构建 Encoder_MLP_3DTensorFlat 实例。
    
    用于 scheme="3d_tensor"，将 (D, N, C) tensor 按 D-N-C 顺序 flatten 后走 MLP。
    
    Args:
        actions: 动作列表（create_action_mapping 生成）
        max_gates: D = 最大门数
        net_cfg: 网络配置字典
    
    Returns:
        Encoder_MLP_3DTensorFlat 实例
    """
    return Encoder_MLP_3DTensorFlat.from_cfg(actions=actions, max_gates=max_gates, cfg=net_cfg or {})
