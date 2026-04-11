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
from utils import set_seed, Normalizer, restore_model
from utils.rollout_utils import *
from utils.renderer import *
from itertools import islice

os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # NOTE hardcode now to enforce single gpu

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dir = "/sda1/yanghuoshan/projects/BSMS-GNN/src/figs/new_bsms/"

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

    n = 5  
    batch = next(islice(test_loader, n, n+1))

    
    # to device
    batch = trainer.move_to_device(batch)

    node_info_inp, node_info_tar, node_mask, m_gs, m_ids = batch

    node_info_inp = node_info_inp.squeeze(0)
    node_info_tar = node_info_tar.squeeze(0)
    node_mask = node_mask.squeeze(0)

    # Prepare the pred results container
    results = node_info_tar.new_zeros(node_info_tar.shape)

    IC = node_info_inp[0:1].clone()

    # Rollout
    # (T-1, N, C)
    results = rollout_one_traj_dynamic_IC(trainer, node_info_inp, results, node_mask[0], m_gs, m_ids, cfg)
    print(results.shape)
    # extract pos and edges
    node_pos = node_info_inp[0][..., -(1 + cfg.model.pos_dim) : -1].clone().cpu()
    flat_edges = m_gs[0].squeeze(0).clone().cpu()
    results = results.cpu()[...,:cfg.model.pos_dim]
    node_info_tar = node_info_tar.cpu()[...,:cfg.model.pos_dim]
    renderer(node_pos=node_pos, flag_edges=flat_edges, save_path='./figs/ns/graph.png')

    min, max =renderer_animation_slice_auto_faces(node_pos=node_pos, flag_edges=flat_edges, velocity=node_info_tar, save_path=dir+'render_slice_gt_xz30.gif')
    print('gt output complete')
    renderer_animation_slice_auto_faces(node_pos=node_pos, flag_edges=flat_edges, velocity=results, save_path=dir+'render_slice_pre_xz30.gif',min=min,max=max)
    print('prediction output complete')
    
    # Get SE
    se = (results - node_info_tar) ** 2
    renderer_animation_slice_auto_faces(node_pos=node_pos, flag_edges=flat_edges, velocity=se, save_path=dir+'render_slice_se_xz30.gif',min=min,max=max)
    print('se output complete')
    
@hydra.main(version_base=None, config_path="../configs/", config_name="airway")
def main(cfg: DictConfig):
    run_rollout(cfg)


if __name__ == "__main__":
    main()
