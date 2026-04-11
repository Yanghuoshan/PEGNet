import torch
import numpy as np
from trainer.trainer import Trainer

class UniTrainer(Trainer):
    def __init__(self, model, model_cfg, opt_cfg):
        super().__init__(model, model_cfg, opt_cfg)

    def divergence_free_loss(self, pos, vel, edge_index, mask):
        """
        pos: Tensor of shape [N, D] - positions of nodes
        vel: Tensor of shape [N, D] - velocity vectors at each node
        edge_index: LongTensor of shape [2, E] - graph edges (COO format)

        Returns:
            Scalar tensor representing the divergence loss
        """
        vel = vel.squeeze(0)

        i, j = edge_index[0], edge_index[1]  # edge from i -> j

        # Compute direction vectors d_ij (from i to j)
        d_ij = pos[j] - pos[i]
        d_ij = torch.nn.functional.normalize(d_ij, dim=1)

        # Compute velocity differences (u_j - u_i)
        u_diff = vel[j] - vel[i]

        # Project velocity difference onto direction vector
        proj = torch.sum(u_diff * d_ij, dim=1)  # shape: [E]

        # Sum projections per node i
        N = pos.size(0)
        proj_sum = torch.zeros(N, device=pos.device).scatter_add(0, i, proj)
        
        # Count neighbors per node
        deg = torch.zeros(N, device=pos.device).scatter_add(0, i, torch.ones_like(proj))

        # Avoid division by zero
        deg = deg.clamp(min=1.0)
        avg_proj = proj_sum / deg
        avg_proj = avg_proj * mask

        # Final loss: mean squared average projection per node
        loss = torch.mean(avg_proj ** 2)
        return loss

    def mass_loss(self, pos, vel, concentration_t, concentration_t_plus_1, edge_index, mask):
        """
        Calculates the mass conservation loss for PyG flattened node features.
        """
        # Ensure dimensions match
        if vel.dim() == 3:
            vel = vel.squeeze(0)
        if concentration_t.dim() > 1:
            concentration_t = concentration_t.squeeze(-1)
        if concentration_t_plus_1.dim() > 1:
            concentration_t_plus_1 = concentration_t_plus_1.squeeze(-1)

        i, j = edge_index[0], edge_index[1]  # edge from i -> j

        # Node properties for edge endpoints
        c_i_t = concentration_t[i]
        c_j_t = concentration_t[j]

        # Compute direction vectors d_ij (from i to j)
        pos_i = pos[i]
        pos_j = pos[j]
        d_ij = pos_j - pos_i

        # Compute velocity dot product with direction vector (u_i^t . d_ij)
        vel_i_dot_d = torch.sum(vel[i] * d_ij, dim=1)  # shape: [E]
        vel_j_dot_d = torch.sum(vel[j] * d_ij, dim=1)  # shape: [E]

        # Mass conservation term for each edge
        mass_term_edge = (vel_i_dot_d * c_i_t) - (vel_j_dot_d * c_j_t)  # shape: [E]

        # Sum mass conservation term per node i
        N = pos.size(0)
        mass_sum = torch.zeros(N, device=pos.device).scatter_add_(0, i, mass_term_edge)
        
        # Add the concentration change (c_i_t_plus_1 - c_i_t) for each node
        concentration_change = concentration_t_plus_1 - concentration_t
        mass_sum += concentration_change  # shape: [N]

        # Apply node_mask: only calculate loss for nodes where mask == 1
        masked_mass_sum = mass_sum * mask.squeeze(-1)

        # Final loss: root mean squared mass conservation error per node
        loss = torch.mean(masked_mass_sum ** 2)
        loss = torch.sqrt(loss + 1e-8)
        return loss

    def _loss_fn(self, data):
        """
        Calculate the loss function with DivLoss and MassLoss based on config.
        """
        pred = self.get_pred(data)
        tar, mask = self.get_label_mask(data)

        # Basic RMSE Loss
        se = (pred - tar) ** 2
        rmse = torch.sqrt((se * mask).sum() / mask.sum() / se.shape[-1])

        total_loss = rmse

        div_weight = getattr(self.opt_cfg.loss_weights, 'divergence', 0.0) if hasattr(self.opt_cfg, 'loss_weights') else 0.0
        mass_weight = getattr(self.opt_cfg.loss_weights, 'mass', 0.0) if hasattr(self.opt_cfg, 'loss_weights') else 0.0

        if div_weight > 0.0 or mass_weight > 0.0:
            pos, _ = self.model._get_pos_type(data[0].x)

            if div_weight > 0.0:
                vel_pred = pred[..., 0:self.model.pos_dim]
                div = self.divergence_free_loss(pos, vel_pred, data[0].edge_index, mask)
                total_loss += div_weight * div

            if mass_weight > 0.0:
                vel = data[0].x[..., :self.model.pos_dim]
                c_t = data[0].x[..., -1]
                c_t_plus_1 = pred[..., -1]
                mass_term = self.mass_loss(pos, vel, c_t, c_t_plus_1, data[0].edge_index, mask)
                total_loss += mass_weight * mass_term

        return total_loss
