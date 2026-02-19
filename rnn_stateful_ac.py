"""
RNN Stateful Actor-Critic 模块

实现真正的 RNN 增量推理：
- 推理时（数据收集）：使用 encoder.step()，每步只处理 1 个新 token，O(1) 复杂度
- 训练时（PPO update）：使用 encoder.forward()，处理完整序列，保证 log_prob 正确

核心优势：
1. 递归增量计算：每步 O(1) 而不是 O(T)
2. 隐藏状态记忆：h1→h2→h3 状态链传递，历史信息压缩编码在隐藏状态中
3. 真正的序列决策：像人类一样"一步一步思考"

使用方式：
    from rnn_stateful_ac import StatefulActorCritic, StatefulActorWrapper, StatefulCriticWrapper
    
    # 创建模型
    ac = StatefulActorCritic(encoder, shared, feat_dim, act_dim)
    actor = StatefulActorWrapper(ac)
    critic = StatefulCriticWrapper(ac)
    
    # 推理时（数据收集）
    ac.set_incremental_mode(True)
    hidden = ac.init_rnn_hidden(batch_size=n_envs)
    for step in episode:
        logits, hidden = actor(obs, state=hidden)
        action = sample(logits)
        obs, reward, done, info = env.step(action)
        if done:
            hidden = ac.reset_hidden_for_env(hidden, env_idx)
    
    # 训练时（PPO update）
    ac.set_incremental_mode(False)
    # 正常使用完整序列处理
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any, Union

from encoders.encoder_RNN import Encoder_RNN


def is_rnn_encoder(encoder: nn.Module) -> bool:
    """检查 encoder 是否是支持增量推理的 RNN encoder"""
    return (isinstance(encoder, Encoder_RNN)
            and hasattr(encoder, 'step')
            and hasattr(encoder, 'init_hidden')
            and getattr(encoder, 'supports_incremental', True))


class SharedMLP(nn.Module):
    """
    Shared MLP layer between encoder and heads.
    复制自 train.py，保持兼容。
    """
    def __init__(self, in_dim, out_dim=256, act="silu", use_ln=True, dropout=0.0):
        super().__init__()
        self.proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        
        act_lower = (act or "none").lower()
        if act_lower == "silu" or act_lower == "swish":
            self.act = nn.SiLU()
        elif act_lower == "relu":
            self.act = nn.ReLU()
        elif act_lower == "gelu":
            self.act = nn.GELU()
        elif act_lower == "none" or act_lower == "identity":
            self.act = nn.Identity()
        else:
            self.act = nn.SiLU()
        
        self.ln = nn.LayerNorm(out_dim) if use_ln else nn.Identity()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, z):
        return self.dropout(self.ln(self.act(self.proj(z))))


class StatefulActorCritic(nn.Module):
    """
    支持 RNN 状态管理的 Actor-Critic 模块。
    
    两种工作模式：
    1. 增量模式（incremental_mode=True）：推理时使用
       - 使用 encoder.step() 单步处理
       - 维护和传递隐藏状态
       - O(1) 复杂度
    
    2. 完整序列模式（incremental_mode=False）：训练时使用
       - 使用 encoder.forward() 处理完整序列
       - 不使用隐藏状态
       - 保证 log_prob 计算正确
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        shared: nn.Module,
        feat_dim: int,
        act_dim: int,
    ):
        super().__init__()
        self.encoder = encoder
        self.shared = shared
        self.actor_head = nn.Linear(feat_dim, act_dim)
        self.critic_head = nn.Linear(feat_dim, 1)
        
        # RNN 状态管理
        self._is_rnn = is_rnn_encoder(encoder)
        self._incremental_mode = False  # 默认使用完整序列模式（训练模式）
        
        # Trace 缓存（与原 ActorCritic 兼容）
        self.trace_enabled = False
        self.trace_actor_cache = []
        self.trace_value_cache = []
    
    @property
    def is_rnn(self) -> bool:
        """是否是 RNN encoder"""
        return self._is_rnn
    
    @property
    def incremental_mode(self) -> bool:
        """是否处于增量推理模式"""
        return self._incremental_mode
    
    def set_incremental_mode(self, mode: bool):
        """
        设置推理模式。
        
        Args:
            mode: True=增量模式（推理），False=完整序列模式（训练）
        """
        if mode and not self._is_rnn:
            print("[warn] set_incremental_mode(True) called but encoder is not RNN, ignored.")
            return
        self._incremental_mode = mode
    
    def init_rnn_hidden(self, batch_size: int = 1, device: Optional[torch.device] = None):
        """
        初始化 RNN 隐藏状态。
        
        Args:
            batch_size: batch 大小（通常是 n_envs）
            device: 目标设备
        
        Returns:
            hidden: 隐藏状态（LSTM 返回 (h, c)，GRU 返回 h）
        """
        if not self._is_rnn:
            return None
        if device is None:
            device = next(self.parameters()).device
        return self.encoder.init_hidden(batch_size, device)
    
    def reset_hidden_for_env(self, hidden, env_idx: int):
        """
        重置指定环境的隐藏状态（episode 结束时调用）。
        
        Args:
            hidden: 当前隐藏状态
            env_idx: 要重置的环境索引
        
        Returns:
            new_hidden: 更新后的隐藏状态
        """
        if hidden is None:
            return None
        
        if isinstance(hidden, tuple):
            # LSTM: (h, c)
            h, c = hidden
            h = h.clone()
            c = c.clone()
            h[:, env_idx, :] = 0
            c[:, env_idx, :] = 0
            return (h, c)
        else:
            # GRU: h
            h = hidden.clone()
            h[:, env_idx, :] = 0
            return h
    
    def reset_hidden_for_envs(self, hidden, env_indices):
        """
        批量重置多个环境的隐藏状态。
        
        Args:
            hidden: 当前隐藏状态
            env_indices: 要重置的环境索引列表
        
        Returns:
            new_hidden: 更新后的隐藏状态
        """
        if hidden is None or len(env_indices) == 0:
            return hidden
        
        for idx in env_indices:
            hidden = self.reset_hidden_for_env(hidden, idx)
        return hidden
    
    # ========================================================================
    # Trace 缓存方法（与原 ActorCritic 兼容）
    # ========================================================================
    
    def enable_trace(self):
        """启用 trace 缓存"""
        self.trace_enabled = True
        self.trace_actor_cache.clear()
        self.trace_value_cache.clear()

    def disable_trace(self):
        """禁用 trace 缓存"""
        self.trace_enabled = False
        self.trace_actor_cache.clear()
        self.trace_value_cache.clear()

    def get_trace_cache(self):
        """返回 trace 缓存"""
        return self.trace_actor_cache, self.trace_value_cache
    
    # ========================================================================
    # 核心前向方法
    # ========================================================================
    
    def _extract_last_action(self, obs) -> Optional[torch.Tensor]:
        """
        从 obs 中提取最后一个 action（用于增量模式）。
        
        Args:
            obs: observation dict，包含 "state" 字段
        
        Returns:
            last_action: 最后一个有效 action [B]，如果序列为空则返回 pad token
        """
        state = obs.get("state") if isinstance(obs, dict) else obs
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)
        
        device = next(self.parameters()).device
        state = state.to(device)
        
        # state: [B, T] 或 [T]
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        B, T = state.shape
        
        # 找到每个序列的最后一个有效 token
        # 有效 token: >= 0（-1 是 padding）
        valid_mask = (state >= 0)  # [B, T]
        
        # 计算每个序列的有效长度
        lengths = valid_mask.sum(dim=1)  # [B]
        
        # 获取最后一个有效 token
        last_actions = torch.full((B,), self.encoder.pad_id, dtype=torch.long, device=device)
        for i in range(B):
            L = lengths[i].item()
            if L > 0:
                last_actions[i] = state[i, L - 1]
        
        return last_actions
    
    def _zh_incremental(self, obs, hidden):
        """
        增量模式的特征提取：只处理最后一个 token。
        
        Args:
            obs: observation
            hidden: 当前隐藏状态
        
        Returns:
            z: encoder 输出 [B, enc_dim]
            h: shared 输出 [B, feat_dim]
            new_hidden: 更新后的隐藏状态
        """
        # 提取最后一个 action
        last_action = self._extract_last_action(obs)
        
        # 使用 encoder.step() 进行单步推理
        z, new_hidden = self.encoder.step(last_action, hidden)
        h = self.shared(z)
        
        return z, h, new_hidden
    
    def _zh_full_sequence(self, obs):
        """
        完整序列模式的特征提取：处理整个序列。
        
        Args:
            obs: observation
        
        Returns:
            z: encoder 输出 [B, enc_dim]
            h: shared 输出 [B, feat_dim]
        """
        state = obs.get("state") if isinstance(obs, dict) else obs
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)
        state = state.to(next(self.parameters()).device)
        
        z = self.encoder(state)
        h = self.shared(z)
        return z, h
    
    def forward_actor(
        self,
        obs,
        state=None,  # RNN hidden state
        info=None,
    ) -> Tuple[torch.Tensor, Any]:
        """
        Actor 前向传播。
        
        Args:
            obs: observation dict
            state: RNN 隐藏状态（增量模式下使用）
            info: 可选的 info dict，用于写入中间结果
        
        Returns:
            logits: 动作 logits [B, act_dim]
            new_state: 更新后的隐藏状态（增量模式）或 None（完整序列模式）
        """
        mask = obs.get("action_mask", None) if isinstance(obs, dict) else None
        
        # 根据模式选择处理方式
        if self._incremental_mode and self._is_rnn and state is not None:
            # 增量模式：单步处理
            z, feat, new_state = self._zh_incremental(obs, state)
        else:
            # 完整序列模式
            z, feat = self._zh_full_sequence(obs)
            new_state = state  # 保持不变
        
        logits = self.actor_head(feat)
        
        # 应用 action mask
        if mask is not None:
            m = torch.as_tensor(mask, device=logits.device).bool()
            logits = logits.masked_fill(~m, -1e9)
        
        # 写入 info
        if info is not None and isinstance(info, dict):
            info["z"] = z.detach()
            info["h"] = feat.detach()
            info["embedding"] = feat.detach()
            info["logits"] = logits.detach()
            if mask is not None:
                info["mask"] = torch.as_tensor(mask, device=logits.device).detach()
        
        # Trace 缓存
        if self.trace_enabled:
            mask_tensor = torch.as_tensor(mask, device=logits.device) if mask is not None else torch.ones_like(logits, dtype=torch.bool)
            self.trace_actor_cache.append((
                z.detach().cpu(),
                feat.detach().cpu(),
                logits.detach().cpu(),
                mask_tensor.detach().cpu(),
            ))
        
        return logits, new_state
    
    def forward_critic(
        self,
        obs,
        state=None,
        info=None,
    ) -> torch.Tensor:
        """
        Critic 前向传播。
        
        注意：Critic 在增量模式下也使用完整序列，因为：
        1. Critic 只用于训练，不影响推理效率
        2. 完整序列处理能提供更准确的价值估计
        """
        # Critic 始终使用完整序列模式
        z, feat = self._zh_full_sequence(obs)
        value = self.critic_head(feat).squeeze(-1)
        
        if info is not None and isinstance(info, dict):
            info["value"] = value.detach()
        
        if self.trace_enabled:
            self.trace_value_cache.append(value.detach().cpu())
        
        return value


class StatefulActorWrapper(nn.Module):
    """
    Stateful Actor 包装器，用于 Tianshou 集成。
    
    关键特性：
    - 自动管理 RNN 隐藏状态
    - 兼容 Tianshou 的 policy 接口
    """
    
    def __init__(self, ac: StatefulActorCritic):
        super().__init__()
        self.ac = ac
        self.infer_time_total = 0.0
        self.infer_calls = 0

    def forward(self, obs, state=None, info=None):
        """
        前向传播。
        
        Args:
            obs: observation
            state: RNN 隐藏状态
            info: 可选的 info dict
        
        Returns:
            logits: 动作 logits
            new_state: 更新后的隐藏状态
        """
        import time
        t0 = time.perf_counter()
        logits, new_state = self.ac.forward_actor(obs, state=state, info=info)
        self.infer_time_total += time.perf_counter() - t0
        self.infer_calls += 1
        return logits, new_state


class StatefulCriticWrapper(nn.Module):
    """
    Stateful Critic 包装器。
    """
    
    def __init__(self, ac: StatefulActorCritic):
        super().__init__()
        self.ac = ac

    def forward(self, obs, state=None, info=None):
        return self.ac.forward_critic(obs, state=state, info=info)


# ============================================================================
# 辅助函数
# ============================================================================

def create_stateful_ac(
    encoder: nn.Module,
    act_dim: int,
    net_cfg: dict,
    device: str = "cuda",
) -> Tuple[StatefulActorCritic, StatefulActorWrapper, StatefulCriticWrapper]:
    """
    创建支持 RNN 状态管理的 Actor-Critic。
    
    Args:
        encoder: encoder 模块
        act_dim: 动作维度
        net_cfg: 网络配置
        device: 目标设备
    
    Returns:
        ac: StatefulActorCritic
        actor: StatefulActorWrapper
        critic: StatefulCriticWrapper
    """
    enc_out = int(getattr(encoder, "out_dim", net_cfg.get("out_dim", 256)))
    use_ln = bool(net_cfg.get("use_ln", True))
    shared_act = str(net_cfg.get("shared_act", "silu"))
    shared_out = int(net_cfg.get("shared_out_dim", enc_out))
    shared_dropout = float(net_cfg.get("shared_dropout", 0.0))
    
    shared = SharedMLP(
        in_dim=enc_out,
        out_dim=shared_out,
        act=shared_act,
        use_ln=use_ln,
        dropout=shared_dropout
    ).to(device)
    
    ac = StatefulActorCritic(encoder, shared, feat_dim=shared_out, act_dim=act_dim).to(device)
    actor = StatefulActorWrapper(ac)
    critic = StatefulCriticWrapper(ac)
    
    return ac, actor, critic


# ============================================================================
# Self-Test Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("StatefulActorCritic Self-Test")
    print("=" * 60)
    
    # Mock parameters
    A = 32
    actions = [f"gate_{i}" for i in range(A)]
    max_gates = 60
    batch_size = 4
    
    # Create RNN encoder
    from encoders.encoder_RNN import Encoder_RNN
    
    cfg = {
        "embed_dim": 64,
        "rnn_type": "lstm",
        "hidden_size": 100,
        "num_layers": 1,
        "bidirectional": False,
        "pool": "last",
        "out_dim": 128,
    }
    encoder = Encoder_RNN.from_cfg(actions=actions, max_gates=max_gates, cfg=cfg)
    
    # Create StatefulActorCritic
    net_cfg = {"shared_out_dim": 256, "shared_act": "silu", "use_ln": True}
    ac, actor, critic = create_stateful_ac(encoder, act_dim=A, net_cfg=net_cfg, device="cpu")
    
    print(f"\n[Config] is_rnn={ac.is_rnn}, incremental_mode={ac.incremental_mode}")
    
    # Test 1: Full sequence mode
    print("\n--- Test 1: Full sequence mode ---")
    ac.set_incremental_mode(False)
    
    # Mock obs
    state = np.full((batch_size, max_gates), -1, dtype=np.int32)
    state[0, :10] = np.random.randint(0, A, size=10)
    state[1, :20] = np.random.randint(0, A, size=20)
    state[2, :5] = np.random.randint(0, A, size=5)
    # state[3] all -1 (empty circuit)
    
    mask = np.ones((batch_size, A), dtype=np.int8)
    obs = {"state": state, "action_mask": mask}
    
    logits, _ = actor(obs)
    print(f"output logits shape: {logits.shape}")
    assert logits.shape == (batch_size, A), f"Expected ({batch_size}, {A}), got {logits.shape}"
    print("[PASS] Test 1")
    
    # Test 2: Incremental mode
    print("\n--- Test 2: Incremental mode ---")
    ac.set_incremental_mode(True)
    
    # Initialize hidden state
    hidden = ac.init_rnn_hidden(batch_size=batch_size)
    print(f"init hidden: h.shape={hidden[0].shape}, c.shape={hidden[1].shape}")
    
    # Multi-step inference
    for step in range(5):
        # Add a new action per step
        for i in range(batch_size):
            if step < 10:
                state[i, step] = np.random.randint(0, A)
        
        obs = {"state": state, "action_mask": mask}
        logits, hidden = actor(obs, state=hidden)
        print(f"Step {step}: logits.shape={logits.shape}, h.shape={hidden[0].shape}")
    
    print("[PASS] Test 2")
    
    # Test 3: Reset hidden state for single env
    print("\n--- Test 3: Reset hidden state for single env ---")
    hidden_before = hidden[0][0, 0, :5].clone()
    hidden = ac.reset_hidden_for_env(hidden, env_idx=0)
    hidden_after = hidden[0][0, 0, :5]
    print(f"before reset env 0: {hidden_before}")
    print(f"after reset env 0: {hidden_after}")
    assert (hidden_after == 0).all(), "Should be all zeros after reset"
    print("[PASS] Test 3")
    
    # Test 4: Critic forward
    print("\n--- Test 4: Critic forward ---")
    value = critic(obs)
    print(f"Value shape: {value.shape}")
    assert value.shape == (batch_size,), f"Expected ({batch_size},), got {value.shape}"
    print("[PASS] Test 4")
    
    print("\n" + "=" * 60)
    print("All self-tests passed!")
    print("=" * 60)
