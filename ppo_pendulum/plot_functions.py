import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from models import ActorNetwork, CriticNetwork

# ==================== Beállítások ====================
ACTOR_PATH = "pendulum_actor_ppt.pth"
CRITIC_PATH = "pendulum_critic_ppt.pth"

# Tartományok a 3D ábrához
FI_RANGE = (-np.pi, np.pi)          # φ
FI_DOT_RANGE = (-8.0, 8.0)          # φ̇
GRID_POINTS = 80

# ==================== Modell betöltése ====================
state_dim = 2
action_dim = 1

actor = ActorNetwork(state_dim, action_dim, hidden_size=128)
critic = CriticNetwork(state_dim, hidden_size=128)

actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))
critic.load_state_dict(torch.load(CRITIC_PATH, map_location="cpu"))

actor.eval()
critic.eval()

# ==================== Rács létrehozása ====================
fi_vals = np.linspace(FI_RANGE[0], FI_RANGE[1], GRID_POINTS)
fi_dot_vals = np.linspace(FI_DOT_RANGE[0], FI_DOT_RANGE[1], GRID_POINTS)
FI, FI_DOT = np.meshgrid(fi_vals, fi_dot_vals)

# Állapotok: [φ, φ̇]
states = np.stack([FI.ravel(), FI_DOT.ravel()], axis=1)
states_t = torch.FloatTensor(states)

# ==================== Policy (mean action) és Value ====================
with torch.no_grad():
    # Actor: mean action (determinisztikus policy)
    mu, _ = actor.forward(states_t)          # ha a forward mean-t és log_std-t ad
    # Ha a te ActorNetwork-ben máshogy hívják, cseréld:
    # mu = actor.get_mean(states_t) 
    policy = mu.squeeze(-1).numpy().reshape(FI.shape)

    # Critic: value function
    values = critic(states_t).squeeze(-1).numpy().reshape(FI.shape)

# ==================== 3D ábrák ====================
fig = plt.figure(figsize=(14, 6))

# Policy
ax1 = fig.add_subplot(121, projection='3d')
surf1 = ax1.plot_surface(FI, FI_DOT, policy, cmap='coolwarm', edgecolor='none', alpha=0.9)
ax1.set_xlabel('φ (rad)')
ax1.set_ylabel('φ̇ (rad/s)')
ax1.set_zlabel('Policy (erő / nyomaték)')
ax1.set_title('Policy (mean action)')
fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)

# Value function
ax2 = fig.add_subplot(122, projection='3d')
surf2 = ax2.plot_surface(FI, FI_DOT, values, cmap='viridis', edgecolor='none', alpha=0.9)
ax2.set_xlabel('φ (rad)')
ax2.set_ylabel('φ̇ (rad/s)')
ax2.set_zlabel('Value V(s)')
ax2.set_title('Value Function')
fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)

plt.tight_layout()
plt.savefig("policy_value_3d.png", dpi=150, bbox_inches='tight')
plt.show()

print("Ábrák elmentve: policy_value_3d.png")