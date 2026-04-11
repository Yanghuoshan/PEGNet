import wandb
import torch
import os
import hydra
from omegaconf import DictConfig, OmegaConf
import pytz
from trainer import Trainer
from datetime import datetime
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from trainer import Trainer
from datasets import DATSET_HANDLER
from models import BSMS_Simulator, NS_PEGNet_Simulator, NSAD_PEGNet_Simulator
from utils import set_seed, Normalizer, restore_model, rollout_one_traj, rollout_one_traj_dynamic_IC

os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # NOTE hardcode now to enforce single gpu

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def divergence_free_loss(pos, vel, edge_index, node_mask):
    """
    pos: Tensor of shape [B, N, D] - positions of nodes
    vel: Tensor of shape [B, N, D] - velocity vectors at each node
    edge_index: LongTensor of shape [B, 2, E] - graph edges (COO format)

    Returns:
        Scalar tensor representing the divergence loss
    """

    B, N, D = vel.shape
    edge_index = edge_index[0]
    i, j = edge_index[0], edge_index[1]  # edge from i -> j

    # Ensure pos and vel have batch dimension B
    pos_i = pos[:, i, :]  # shape: [B, E, D]
    pos_j = pos[:, j, :]  # shape: [B, E, D]
    vel_i = vel[:, i, :]  # shape: [B, E, D]
    vel_j = vel[:, j, :]  # shape: [B, E, D]

    # Compute direction vectors d_ij (from i to j)
    d_ij = pos_j - pos_i  # shape: [B, E, D]
    # d_ij = torch.nn.functional.normalize(d_ij, dim=2)  # normalize along D (features)

    # Compute velocity differences (u_j - u_i)
    u_diff = vel_j - vel_i  # shape: [B, E, D]

    # Project velocity difference onto direction vector
    proj = torch.sum(u_diff * d_ij, dim=2)  # shape: [B, E]

    # Sum projections per node i (per batch)
    proj_sum = torch.zeros(B, N, device=pos.device)  # shape: [B, N]
    for b in range(B):  # iterate over each batch
        proj_sum[b].scatter_add_(0, i, proj[b])  # aggregate projection sums for each node i in the batch


    # Count neighbors per node (per batch)
    deg = torch.zeros(B, N, device=pos.device)  # shape: [B, N]
    for b in range(B):  # iterate over each batch
        deg[b].scatter_add_(0, i, torch.ones_like(proj[b]))  # count neighbors for each node i in the batch

    # Avoid division by zero
    deg = deg.clamp(min=1.0)
    avg_proj = proj_sum / deg  # shape: [B, N]

    # Apply node_mask: only calculate loss for nodes where node_mask == 1
    node_mask = node_mask.squeeze(-1)  # shape: [N]
    masked_avg_proj = avg_proj * node_mask  # mask the projections

    # Final loss: mean squared average projection per node (across all batches)
    loss = torch.mean(masked_avg_proj ** 2, dim=1)  # shape: [B]
    loss = torch.sqrt(loss) 
    return loss

def mass_loss(pos, vel, concentration_t, concentration_t_plus_1, edge_index, node_mask):
    """
    pos: Tensor of shape [B, N, D] - positions of nodes
    vel: Tensor of shape [B, N, D] - velocity vectors at each node
    concentration_t: Tensor of shape [B, N] - concentration values at time t
    concentration_t_plus_1: Tensor of shape [B, N] - concentration values at time t+1
    edge_index: LongTensor of shape [B, 2, E] - graph edges (COO format)
    node_mask: Tensor of shape [B, N] - mask to apply loss only on selected nodes

    Returns:
        Scalar tensor representing the mass conservation loss
    """

    concentration_t = concentration_t.squeeze(-1)
    concentration_t_plus_1 = concentration_t_plus_1.squeeze(-1)
    B, N = concentration_t.shape
    edge_index = edge_index[0]
    i, j = edge_index[0], edge_index[1]  # edge from i -> j

    # Ensure concentration has batch dimension B
    c_i_t = concentration_t[:, i]  # concentration at time t for node i
    c_j_t = concentration_t[:, j]  # concentration at time t for node j
    c_i_t_plus_1 = concentration_t_plus_1[:, i]  # concentration at time t+1 for node i
    c_j_t_plus_1 = concentration_t_plus_1[:, j]  # concentration at time t+1 for node j

    # Compute direction vectors d_ij (from i to j)
    pos_i = pos[:, i, :]  # shape: [B, E, D]
    pos_j = pos[:, j, :]  # shape: [B, E, D]
    d_ij = pos_j - pos_i  # shape: [B, E, D]

    # Compute velocity dot product with direction vector (u_i^t . d_ij)
    vel_i_dot_d = torch.sum(vel[:, i, :] * d_ij, dim=2)  # shape: [B, E]
    vel_j_dot_d = torch.sum(vel[:, j, :] * d_ij, dim=2)  # shape: [B, E]

    # Mass conservation term for each edge
    mass_term_edge = (vel_i_dot_d * c_i_t) - (vel_j_dot_d * c_j_t)  # shape: [B, E]

    # Sum mass conservation term per node (per batch)
    mass_sum = torch.zeros(B, N, device=pos.device)  # shape: [B, N]
    
    # Distribute the mass terms back to each node i, j
    for b in range(B):  # iterate over each batch
        # Distribute mass term for node i
        mass_sum[b].scatter_add_(0, i, mass_term_edge[b])  # aggregate mass terms for node i

    # Add the concentration change (c_i_t_plus_1 - c_i_t) for each node
    concentration_change = concentration_t_plus_1 - concentration_t
    
    # Sum the concentration change to the mass terms
    mass_sum += concentration_change  # shape: [B, N]

    # Apply node_mask: only calculate loss for nodes where node_mask == 1
    node_mask = node_mask.squeeze(-1)  # shape: [N]
    masked_mass_sum = mass_sum * node_mask  # mask the mass sum

    # Final loss: mean squared mass conservation error per node (across all batches)
    loss = torch.mean(masked_mass_sum ** 2, dim=1)  # shape: [B]

    # Take the square root of the final loss
    loss = torch.sqrt(loss)  # Take the square root of the loss
    return loss





@torch.no_grad()
def run_rollout(cfg):
    set_seed(cfg.base_seed)
    tc_rng = torch.Generator()
    tc_rng.manual_seed(cfg.base_seed)

    print(OmegaConf.to_yaml(cfg))

    if cfg.board:
        wandb_run = wandb.init(
            project="rollout",
            config=OmegaConf.to_container(cfg, resolve=True),
        )
    else:
        wandb_run = None

    # Model and dataset creation
    dataset_name = cfg.datasets.tf_dataset_name
    if cfg.use_model=='ns_pegnet':
        model = NS_PEGNet_Simulator(cfg.model)
    elif cfg.use_model=='nsad_pegnet':
        model = NSAD_PEGNet_Simulator(cfg.model)
    else:
        model = BSMS_Simulator(cfg.model)
    # restore the model
    ckpt_path = os.path.join(cfg.restore_dir, str(cfg.restore_step) + "_params.pth")
    restore_model(model, ckpt_path)
    model.eval()

    # Trainer creation
    trainer = Trainer(model, cfg.model, cfg.opt)

    # Data loaders creation
    test_datapipe = DATSET_HANDLER[dataset_name](cfg.datasets, 0, cfg.base_seed, "rollout")
    test_loader = DataLoader(test_datapipe, batch_size=1, num_workers=0, pin_memory=True)

    # Printing meta info of the training
    time_stamp = datetime.now(pytz.timezone("America/Los_Angeles")).strftime("%Y%m%d-%H%M%S")
    print("stamp: {}".format(time_stamp))

    # Printing meta info of the training
    time_stamp = datetime.now(pytz.timezone("America/Los_Angeles")).strftime("%Y%m%d-%H%M%S")
    stamp = time_stamp
    print("stamp: {}".format(stamp))

    # Initialize error accumulator
    rmse_accumulator = None
    rmse_accumulators_of_channel = None
    rmse_accumulators_of_time = None
    DVE_accumulators_of_time = None
    MCE_accumulators_of_time = None
    DVE_accumulator = None
    MCE_accumulator = None

    for batch in tqdm(test_loader):
        # to device
        batch = trainer.move_to_device(batch)
        # (1, T-1, N, C+dim+1), (1, T-1, N, C), (1, T-1, N, 1), [m_gs], [m_pooled_ids]
        # where dim + 1 is mesh_pos and node_type
        node_info_inp, node_info_tar, node_mask, m_gs, m_ids = batch
        # remove the batch dimension
        # (T-1, N, C+dim+1)), (T-1, N, C), (T-1, N, 1), [m_gs], [m_pooled_ids]
        node_info_inp = node_info_inp.squeeze(0)
        node_info_tar = node_info_tar.squeeze(0)
        node_mask = node_mask.squeeze(0)

        # Prepare the pred results container
        results = node_info_tar.new_zeros(node_info_tar.shape)
        # Record Initial frame IC
        # (1, N, C+dim+1)
        IC = node_info_inp[0:1].clone()

        # Rollout
        # (T-1, N, C)
        results = rollout_one_traj_dynamic_IC(trainer, node_info_inp, results, node_mask[0], m_gs, m_ids, cfg)

        # If the error accumulators are not initialized, initialize them
        if rmse_accumulator is None:
            rmse_accumulator = Normalizer(size=1, device=device, name="rmse_accumulator")
        if rmse_accumulators_of_channel is None:
            rmse_accumulators_of_channel = Normalizer(
                size=results.shape[-1], device=device, name="rmse_accumulators_of_channel"
            )
        if rmse_accumulators_of_time is None:
            rmse_accumulators_of_time = Normalizer(
                size=results.shape[0], device=device, name="rmse_accumulators_of_time"
            )
        if DVE_accumulators_of_time is None:
            DVE_accumulators_of_time = Normalizer(
                size=results.shape[0], device=device, name="DVE_accumulators_of_time"
            )
        if MCE_accumulators_of_time is None:
            MCE_accumulators_of_time = Normalizer(
                size=results.shape[0], device=device, name="MCE_accumulators_of_time"
            )
        if DVE_accumulator is None:
            DVE_accumulator = Normalizer(
                size = 1, device=device, name="DVE_accumulator"
            ) 
        if MCE_accumulator is None:
            MCE_accumulator = Normalizer(
                size = 1, device=device, name="MCE_accumulator"
            )

        # (T-1, N, C)
        se = (results - node_info_tar) ** 2
        # Get RMSE
        rmse = torch.sqrt((se * node_mask).sum() / node_mask.sum() / se.shape[-1])
        # make shpae (1,1)
        rmse = rmse.unsqueeze(0).unsqueeze(0)
        # GET RMSE error over the nodes only
        # so the shape is (T-1,C)
        rmse_c = torch.sqrt((se * node_mask).sum(dim=1) / node_mask.sum(dim=1))
        rmse_t = rmse_c.detach().clone().T

        # Get DVE
        pos, _ = model._get_pos_type(node_info_inp)
        DVE = divergence_free_loss(pos, results[..., 0:model.pos_dim], m_gs[0], node_mask[0])
        DVE_t = DVE.detach().clone().T
        mean_DVE = torch.mean(DVE_t)

        # Get MCE
        c = node_info_inp[..., model.pos_dim:model.pos_dim+1]
        c_result = results[..., model.pos_dim:model.pos_dim+1]
        c[1:] = c_result[:-1]
        MCE = mass_loss(pos, results[..., 0:model.pos_dim], c, c_result, m_gs[0], node_mask[0])
        MCE_t = MCE.detach().clone().T
        mean_MCE = torch.mean(MCE_t)

        # Accumulate the error
        rmse_accumulator(rmse, accumulate=True)
        rmse_accumulators_of_channel(rmse_c, accumulate=True)
        rmse_accumulators_of_time(rmse_t, accumulate=True)
        DVE_accumulators_of_time(DVE_t, accumulate=True)
        MCE_accumulators_of_time(MCE_t, accumulate=True)
        DVE_accumulator(mean_DVE, accumulate=True)
        MCE_accumulator(mean_MCE, accumulate=True)

    # Post-processing: compute the overall statistics for each dataset type
    print("\n-------------- Printing error averaged over time and channel --------------\n")
    mean_rmse, std_rmse = rmse_accumulator.mean(), rmse_accumulator.std_with_epsilon()
    mean_DVE = DVE_accumulator.mean()
    mean_MCE = MCE_accumulator.mean()
    # print(mean_rmse.shape)
    # to numpy
    mean_rmse = mean_rmse.cpu().numpy()
    std_rmse = std_rmse.cpu().numpy()
    mean_DVE = mean_DVE.cpu().numpy()
    mean_MCE = mean_MCE.cpu().numpy() 

    print(f"Mean error:   {mean_rmse.item():.6f}")
    print(f"Std error:    {std_rmse.item():.6f}")
    print(f"Mean DVE:    {mean_DVE.item()}")
    print(f"Mean MCE:    {mean_MCE.item()}")
    print()
    print()

    print("-------------- Printing error for each channel --------------\n")
    mean_rmse_c, std_rmse_c = rmse_accumulators_of_channel.mean(), rmse_accumulators_of_channel.std_with_epsilon()
    # print(mean_rmse_c.shape)
    # to numpy
    mean_rmse_c = mean_rmse_c.cpu().numpy()
    std_rmse_c = std_rmse_c.cpu().numpy()

    print(f"Mean error each channel:   {mean_rmse_c.tolist()}")
    print(f"Std error each channel:    {std_rmse_c.tolist()}")
    print()
    print()

    print("-------------- Printing error for 0, 5, 10, 50, last steps --------------\n")
    mean_rmse_t, std_rmse_t = rmse_accumulators_of_time.mean(), rmse_accumulators_of_time.std_with_epsilon()

    mean_DVE_t, std_DVE_t = DVE_accumulators_of_time.mean(), DVE_accumulators_of_time.std_with_epsilon()

    mean_MCE_t, std_MCE_t = MCE_accumulators_of_time.mean(), MCE_accumulators_of_time.std_with_epsilon()
    # print(mean_rmse_t.shape)
    # to numpy
    mean_rmse_t = mean_rmse_t.cpu().numpy()
    std_rmse_t = std_rmse_t.cpu().numpy()

    mean_DVE_t = mean_DVE_t.cpu().numpy()
    std_DVE_t = std_DVE_t.cpu().numpy()

    mean_MCE_t = mean_MCE_t.cpu().numpy()

    T_len = mean_rmse_t.shape[0]

    # if T_len >= 701:
    #     print(f"Mean error at 0, 5, 10, 50, 100, 200, 300, 400, 500, 600, 700, last step: {mean_rmse_t[[0, 5, 10, 50, 100, 200, 300, 400, 500, 600, 700, -1]]}")
    #     print(f"Std error at 0, 5, 10, 50, 100, 200, 300, 400, 500, 600, 700, last step: {std_rmse_t[[0, 5, 10, 50, 100, 200, 300, 400, 500, 600, 700, -1]]}")
    if T_len >= 51:
        print(f"Mean error at 0, 5, 10, 50, last steps: {mean_rmse_t[[0, 5, 10, 50, -1]]}")
        print(f"Std error at 0, 5, 10, 50, last steps: {std_rmse_t[[0, 5, 10, 50, -1]]}")
        print(f"Mean DVE at 0, 5, 10, 50, last steps: {mean_DVE_t[[0, 5, 10, 50, -1]]}")
        print(f"Mean MCE at 0, 5, 10, 50, last steps: {mean_MCE_t[[0, 5, 10, 50, -1]]}")
    elif T_len >= 10:
        print(f"Mean error at 0, 5, 10, last steps: {mean_rmse_t[[0, 5, 10, -1]]}")
        print(f"Std error at 0, 5, 10, last steps: {std_rmse_t[[0, 5, 10, -1]]}")
        print(f"Mean DVE at 0, 5, 10, last steps: {mean_DVE_t[[0, 5, 10, -1]]}")
        print(f"Mean MCE at 0, 5, 10, last steps: {mean_MCE_t[[0, 5, 10, -1]]}")
    elif T_len >= 6:
        print(f"Mean error at 0, 5, last steps: {mean_rmse_t[[0, 5, -1]]}")
        print(f"Std error at 0, 5, last steps: {std_rmse_t[[0, 5, -1]]}")
        print(f"Mean DVE at 0, 5, last steps: {mean_DVE_t[[0, 5, -1]]}")
        print(f"Mean MCE at 0, 5, last steps: {mean_MCE_t[[0, 5, -1]]}")
    elif T_len >= 2:
        print(f"Mean error at 0, last steps: {mean_rmse_t[[0, -1]]}")
        print(f"Std error at 0, last steps: {std_rmse_t[[0, -1]]}")
        print(f"Mean DVE at 0, last steps: {mean_DVE_t[[0, -1]]}")
        print(f"Mean DVE at 0, last steps: {mean_MCE_t[[0, -1]]}")
    else:
        print("There is only one time step, no statistics to show.")


    print()
    print()

    # def plot_and_save_rmse(mean_rmse_t, save_path="rmse_over_time.png"):
    #     from matplotlib import pyplot as plt
    #     import numpy as np
    #     T = mean_rmse_t.shape[0]
    #     time_steps = np.arange(T)

    #     plt.figure(figsize=(8, 5))
    #     plt.plot(time_steps, mean_rmse_t.squeeze(), label='Total RMSE', 
    #          linewidth=1.2, linestyle='-', color='black')
    #     plt.xlabel("Time Step")
    #     plt.ylabel("RMSE")
    #     plt.title("RMSE over Time")
    #     plt.grid(True)
    #     plt.tight_layout()
    #     plt.savefig(save_path, dpi=300)
    #     plt.close()mnj
    #     print(f"图表已保存至：{save_path}")
    # plot_and_save_rmse(mean_rmse_t, './figs/rmse_over_time.png')


@hydra.main(version_base=None, config_path="../configs/", config_name="concentration")
def main(cfg: DictConfig):
    run_rollout(cfg)


if __name__ == "__main__":
    main()
