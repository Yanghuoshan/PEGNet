import torch
import numpy as np
from trainer.trainer import Trainer
from utils import WarmupCosineDecayScheduler
from torchsummary import summary

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MassLoss_Trainer(Trainer):
    def __init__(self, model, model_cfg, opt_cfg):
        super().__init__(model, model_cfg, opt_cfg)
        
    def mass_loss(self, pos, vel, concentration_t, concentration_t_plus_1, edge_index, mask):
        """
        Calculates the mass conservation loss for PyG flattened node features.
        
        pos: Tensor of shape [N, D] - positions of nodes
        vel: Tensor of shape [N, D] - velocity vectors at each node
        concentration_t: Tensor of shape [N] - concentration values at time t
        concentration_t_plus_1: Tensor of shape [N] - concentration values at time t+1
        edge_index: LongTensor of shape [2, E] - graph edges (COO format)
        mask: Tensor of shape [N] - mask to apply loss only on selected nodes

        Returns:
            Scalar tensor representing the mass conservation loss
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
        Calculate the loss function with Mass Conservation Error (MCE)
        """
        pred = self.get_pred(data)
        tar, mask = self.get_label_mask(data)

        # Basic RMSE Loss
        se = (pred - tar) ** 2
        rmse = torch.sqrt((se * mask).sum() / mask.sum() / se.shape[-1])

        # Get position from data using model's helper
        pos, _ = self.model._get_pos_type(data[0].x)
        
        # Note: 
        # You will need to extract `vel` and `concentration_t` from `data[0].x` 
        # and `concentration_t_plus_1` from `pred` matching your dimension logic.
        # Below is a standard assumption that:
        # - velocity is predicted in first `pos_dim` indices or available in `data[0].x`
        # - concentration is what we are predicting. Target is `pred`.
        # Please adjust the index unpacking below to match your dataset definition.
        
        # Example unpacking (Adjust to your exact index mapping):
        vel = data[0].x[..., :self.model.pos_dim]   # assuming velocity is in first pos_dims of x
        c_t = data[0].x[..., -1]                    # assuming concentration_t is the last feature of x
        c_t_plus_1 = pred[..., -1]                  # assuming concentration_t_plus_1 is the last feature of pred

        mass_term = self.mass_loss(pos, vel, c_t, c_t_plus_1, data[0].edge_index, mask)

        # Weighting mass_term based on config
        mass_weight = getattr(self.opt_cfg.loss_weights, 'mass', 1.0) if hasattr(self.opt_cfg, 'loss_weights') else 1.0
        
        return rmse + mass_weight * mass_term
