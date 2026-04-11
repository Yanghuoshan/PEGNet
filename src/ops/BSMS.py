import torch.nn as nn
from .basic import GMP, NS_GMP, PDE_GuideMP, Unpool, WeightedEdgeConv, GS_GMP
from graph_wrappers import BistrideMultiLayerGraph
import numpy as np
import torch


class BSGMP(nn.Module):
    """Bistride Graph Message Passing (BSGMP) network for hierarchical graph processing."""

    def __init__(self, unet_depth, latent_dim, hidden_layer, pos_dim):
        """
        Initialize the BSGMP network.

        Parameters
        ----------
        unet_depth : int
            Number of unet depth in the network.
            NOTE this excepts the top level
        latent_dim : int
            Latent dimension for the graph nodes and edges.
        hidden_layer : int
            Number of hidden layers in the MLPs.
        pos_dim : int
            Dimension of the physical position (in Euclidean space).
        """
        super(BSGMP, self).__init__()
        self.bottom_gmp = GMP(latent_dim, hidden_layer, pos_dim)
        self.down_gmps = nn.ModuleList()
        self.up_gmps = nn.ModuleList()
        self.unpools = nn.ModuleList()
        self.unet_depth = unet_depth
        self.edge_conv = WeightedEdgeConv()
        for _ in range(self.unet_depth):
            self.down_gmps.append(GMP(latent_dim, hidden_layer, pos_dim))
            self.up_gmps.append(GMP(latent_dim, hidden_layer, pos_dim))
            self.unpools.append(Unpool())

    def forward(self, h, m_ids, m_gs, pos):
        """
        Forward pass for the BSGMP network.

        Parameters
        ----------
        h : torch.Tensor
            Node features of shape [B, N, F] or [N, F].
        m_ids : list of torch.Tensor
            Indices for pooling/unpooling nodes at each level.
        m_gs : list of torch.Tensor
            Graph connectivity (edges) at each level.
        pos : torch.Tensor
            Node positional information of shape [B, N, D] or [N, D].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """

        down_outs = []  # to store output features at each level during down pass
        down_ps = []  # to store positional information at each level during down pass
        cts = []  # to store edge weights for convolution at each level

        w = pos.new_ones((pos.shape[-2], 1))  # Initialize weights
        
        # Down pass
        for i in range(self.unet_depth):
            h = self.down_gmps[i](h, m_gs[i], pos)
            down_outs.append(h)
            down_ps.append(pos)

            # Calculate edge weights
            ew, w = self.edge_conv.cal_ew(w, m_gs[i]) # ew: edge weights, w: node weights
            h = self.edge_conv(h, m_gs[i], ew) # aggregate node features via weighted edges
            pos = self.edge_conv(pos, m_gs[i], ew)
            cts.append(ew)

            # Pooling
            if len(h.shape) == 3:
                h = h[:, m_ids[i]]
            elif len(h.shape) == 2:
                h = h[m_ids[i]]

            if len(pos.shape) == 3:
                pos = pos[:, m_ids[i]]
            elif len(pos.shape) == 2:
                pos = pos[m_ids[i]]

            w = w[m_ids[i]]

        # Bottom pass
        h = self.bottom_gmp(h, m_gs[self.unet_depth], pos)

        # Up pass
        for i in range(self.unet_depth):
            depth_idx = self.unet_depth - i - 1
            g, idx = m_gs[depth_idx], m_ids[depth_idx]
            h = self.unpools[i](h, down_outs[depth_idx].shape[-2], idx)
            # aggregate is False as we are returning the information to previous out degrees.
            h = self.edge_conv(h, g, cts[depth_idx], aggragating=False)
            h = self.up_gmps[i](h, g, down_ps[depth_idx])
            h = h.add(down_outs[depth_idx])

        return h
    

class NS_BSGMP(nn.Module):
    """Bistride Graph Message Passing (BSGMP) network for hierarchical graph processing."""

    def __init__(self, unet_depth, latent_dim, hidden_layer, pos_dim):
        """
        Initialize the BSGMP network.

        Parameters
        ----------
        unet_depth : int
            Number of unet depth in the network.
            NOTE this excepts the top level
        latent_dim : int
            Latent dimension for the graph nodes and edges.
        hidden_layer : int
            Number of hidden layers in the MLPs.
        pos_dim : int
            Dimension of the physical position (in Euclidean space).
        """
        super(NS_BSGMP, self).__init__()
        self.bottom_gmp = NS_GMP(latent_dim, hidden_layer, pos_dim)
        self.down_gmps = nn.ModuleList()
        self.up_gmps = nn.ModuleList()
        self.unpools = nn.ModuleList()
        self.unet_depth = unet_depth
        self.edge_conv = WeightedEdgeConv()
        for _ in range(self.unet_depth):
            self.down_gmps.append(NS_GMP(latent_dim, hidden_layer, pos_dim))
            self.up_gmps.append(NS_GMP(latent_dim, hidden_layer, pos_dim))
            self.unpools.append(Unpool())

    def forward(self, u, p, m_ids, m_gs, pos):
        """
        Forward pass for the BSGMP network.

        Parameters
        ----------
        u : torch.Tensor
            Node features of shape [B, N, F] or [N, F].
        p : torch.Tensor
            Node features of shape [B, N, 1] or [N, 1].
        m_ids : list of torch.Tensor
            Indices for pooling/unpooling nodes at each level.
        m_gs : list of torch.Tensor
            Graph connectivity (edges) at each level.
        pos : torch.Tensor
            Node positional information of shape [B, N, D] or [N, D].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """

        down_outs_u = []  # to store output u at each level during down pass
        down_outs_p = []  # to store output p at each level during down pass
        down_ps = []  # to store positional information at each level during down pass
        cts = []  # to store edge weights for convolution at each level

        w = pos.new_ones((pos.shape[-2], 1))  # Initialize weights

        # Down pass
        for i in range(self.unet_depth):
            u, p = self.down_gmps[i](u, p, m_gs[i], pos)
            down_outs_u.append(u)
            down_outs_p.append(p)
            down_ps.append(pos)

            # Calculate edge weights
            ew, w = self.edge_conv.cal_ew(w, m_gs[i]) # ew: edge weights, w: node weights
            u = self.edge_conv(u, m_gs[i], ew) # aggregate node features via weighted edges
            p = self.edge_conv(p, m_gs[i], ew) # aggregate node features via weighted edges
            pos = self.edge_conv(pos, m_gs[i], ew)
            cts.append(ew)

            # Pooling
            if len(u.shape) == 3:
                u = u[:, m_ids[i]]
            elif len(u.shape) == 2:
                u = u[m_ids[i]]

            if len(p.shape) == 3:
                p = p[:, m_ids[i]]
            elif len(p.shape) == 2:
                p = p[m_ids[i]]

            if len(pos.shape) == 3:
                pos = pos[:, m_ids[i]]
            elif len(pos.shape) == 2:
                pos = pos[m_ids[i]]

            w = w[m_ids[i]]

        # Bottom pass
        u, p = self.bottom_gmp(u, p, m_gs[self.unet_depth], pos)

        # Up pass
        for i in range(self.unet_depth):
            depth_idx = self.unet_depth - i - 1
            g, idx = m_gs[depth_idx], m_ids[depth_idx]
            u = self.unpools[i](u, down_outs_u[depth_idx].shape[-2], idx)
            p = self.unpools[i](p, down_outs_p[depth_idx].shape[-2], idx)
            # aggregate is False as we are returning the information to previous out degrees.
            u = self.edge_conv(u, g, cts[depth_idx], aggragating=False)
            p = self.edge_conv(p, g, cts[depth_idx], aggragating=False)

            u,p = self.up_gmps[i](u, p, g, down_ps[depth_idx])

            u = u.add(down_outs_u[depth_idx])
            p = p.add(down_outs_p[depth_idx])

        return u,p


class PDEGuideGNN(nn.Module):
    def __init__(self, unet_depth, latent_dim, hidden_layer, pos_dim):
        """
        Initialize the BSGMP network.

        Parameters
        ----------
        unet_depth : int
            Number of unet depth in the network.
            NOTE this excepts the top level
        latent_dim : int
            Latent dimension for the graph nodes and edges.
        hidden_layer : int
            Number of hidden layers in the MLPs.
        pos_dim : int
            Dimension of the physical position (in Euclidean space).
        """
        super(PDEGuideGNN, self).__init__()
        self.bottom_gmp = PDE_GuideMP(latent_dim, hidden_layer, pos_dim)
        self.down_gmps = nn.ModuleList()
        self.up_gmps = nn.ModuleList()
        self.unpools = nn.ModuleList()
        self.unet_depth = unet_depth
        self.edge_conv = WeightedEdgeConv()
        for _ in range(self.unet_depth):
            self.down_gmps.append(PDE_GuideMP(latent_dim, hidden_layer, pos_dim))
            self.up_gmps.append(PDE_GuideMP(latent_dim, hidden_layer, pos_dim))
            self.unpools.append(Unpool())

    def forward(self, u, p, c, m_ids, m_gs, pos):
        """
        Forward pass for the BSGMP network.

        Parameters
        ----------
        u : torch.Tensor
            Node features of shape [B, N, F] or [N, F].
        p : torch.Tensor
            Node features of shape [B, N, 1] or [N, 1].
        c : torch.Tensor
            Node features of shape [B, N, 1] or [N, 1].
        m_ids : list of torch.Tensor
            Indices for pooling/unpooling nodes at each level.
        m_gs : list of torch.Tensor
            Graph connectivity (edges) at each level.
        pos : torch.Tensor
            Node positional information of shape [B, N, D] or [N, D].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """

        down_outs_u = []  # to store output u at each level during down pass
        down_outs_p = []  # to store output p at each level during down pass
        down_outs_c = []  # to store output c at each level during down pass
        down_ps = []  # to store positional information at each level during down pass
        cts = []  # to store edge weights for convolution at each level

        w = pos.new_ones((pos.shape[-2], 1))  # Initialize weights

        # Down pass
        for i in range(self.unet_depth):
            u, p, c = self.down_gmps[i](u, p, c, m_gs[i], pos)
            down_outs_u.append(u)
            down_outs_p.append(p)
            down_outs_c.append(c)
            down_ps.append(pos)

            # Calculate edge weights
            ew, w = self.edge_conv.cal_ew(w, m_gs[i]) # ew: edge weights, w: node weights
            u = self.edge_conv(u, m_gs[i], ew) # aggregate node features via weighted edges
            p = self.edge_conv(p, m_gs[i], ew) # aggregate node features via weighted edges
            c = self.edge_conv(c, m_gs[i], ew) # aggregate node features via weighted edges
            pos = self.edge_conv(pos, m_gs[i], ew)
            cts.append(ew)

            # Pooling
            if len(u.shape) == 3:
                u = u[:, m_ids[i]]
            elif len(u.shape) == 2:
                u = u[m_ids[i]]

            if len(p.shape) == 3:
                p = p[:, m_ids[i]]
            elif len(p.shape) == 2:
                p = p[m_ids[i]]

            if len(p.shape) == 3:
                c = c[:, m_ids[i]]
            elif len(p.shape) == 2:
                c = c[m_ids[i]]

            if len(pos.shape) == 3:
                pos = pos[:, m_ids[i]]
            elif len(pos.shape) == 2:
                pos = pos[m_ids[i]]

            w = w[m_ids[i]]

        # Bottom pass
        u, p, c = self.bottom_gmp(u, p, c, m_gs[self.unet_depth], pos)

        # Up pass
        for i in range(self.unet_depth):
            depth_idx = self.unet_depth - i - 1
            g, idx = m_gs[depth_idx], m_ids[depth_idx]
            
            u = self.unpools[i](u, down_outs_u[depth_idx].shape[-2], idx)
            p = self.unpools[i](p, down_outs_p[depth_idx].shape[-2], idx)
            c = self.unpools[i](c, down_outs_c[depth_idx].shape[-2], idx)
            # aggregate is False as we are returning the information to previous out degrees.
            u = self.edge_conv(u, g, cts[depth_idx], aggragating=False)
            p = self.edge_conv(p, g, cts[depth_idx], aggragating=False)
            c = self.edge_conv(c, g, cts[depth_idx], aggragating=False)

            u, p, c = self.up_gmps[i](u, p, c, g, down_ps[depth_idx])

            u = u.add(down_outs_u[depth_idx])
            p = p.add(down_outs_p[depth_idx])
            c = c.add(down_outs_c[depth_idx])

        return u, p, c
    

class CompGuideGNN(nn.Module):
    def __init__(self, unet_depth, latent_dim, hidden_layer, pos_dim):
        """
        Initialize the BSGMP network.

        Parameters
        ----------
        unet_depth : int
            Number of unet depth in the network.
            NOTE this excepts the top level
        latent_dim : int
            Latent dimension for the graph nodes and edges.
        hidden_layer : int
            Number of hidden layers in the MLPs.
        pos_dim : int
            Dimension of the physical position (in Euclidean space).
        """
        super().__init__()
        self.bottom_gmp = CompMP(latent_dim, hidden_layer, pos_dim)
        self.down_gmps = nn.ModuleList()
        self.up_gmps = nn.ModuleList()
        self.unpools = nn.ModuleList()
        self.unet_depth = unet_depth
        self.edge_conv = WeightedEdgeConv()
        for _ in range(self.unet_depth):
            self.down_gmps.append(CompMP(latent_dim, hidden_layer, pos_dim))
            self.up_gmps.append(CompMP(latent_dim, hidden_layer, pos_dim))
            self.unpools.append(Unpool())

    def forward(self, u, ro, m_ids, m_gs, pos):
        """
        Forward pass for the BSGMP network.

        Parameters
        ----------
        u : torch.Tensor
            Node features of shape [B, N, F] or [N, F].
        ro : torch.Tensor
            Node features of shape [B, N, 1] or [N, 1].
        m_ids : list of torch.Tensor
            Indices for pooling/unpooling nodes at each level.
        m_gs : list of torch.Tensor
            Graph connectivity (edges) at each level.
        pos : torch.Tensor
            Node positional information of shape [B, N, D] or [N, D].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """

        down_outs_u = []  # to store output u at each level during down pass
        down_outs_ro = []  # to store output c at each level during down pass
        down_ps = []  # to store positional information at each level during down pass
        cts = []  # to store edge weights for convolution at each level

        w = pos.new_ones((pos.shape[-2], 1))  # Initialize weights

        # Down pass
        for i in range(self.unet_depth):
            u, ro = self.down_gmps[i](u, ro, m_gs[i], pos)
            down_outs_u.append(u)
            down_outs_ro.append(ro)
            down_ps.append(pos)

            # Calculate edge weights
            ew, w = self.edge_conv.cal_ew(w, m_gs[i]) # ew: edge weights, w: node weights
            u = self.edge_conv(u, m_gs[i], ew) # aggregate node features via weighted edges
            ro = self.edge_conv(ro, m_gs[i], ew) # aggregate node features via weighted edges
            pos = self.edge_conv(pos, m_gs[i], ew)
            cts.append(ew)

            # Pooling
            if len(u.shape) == 3:
                u = u[:, m_ids[i]]
            elif len(u.shape) == 2:
                u = u[m_ids[i]]

            if len(ro.shape) == 3:
                ro = ro[:, m_ids[i]]
            elif len(ro.shape) == 2:
                ro = ro[m_ids[i]]

            if len(pos.shape) == 3:
                pos = pos[:, m_ids[i]]
            elif len(pos.shape) == 2:
                pos = pos[m_ids[i]]

            w = w[m_ids[i]]

        # Bottom pass
        u, ro = self.bottom_gmp(u, ro, m_gs[self.unet_depth], pos)

        # Up pass
        for i in range(self.unet_depth):
            depth_idx = self.unet_depth - i - 1
            g, idx = m_gs[depth_idx], m_ids[depth_idx]
            
            u = self.unpools[i](u, down_outs_u[depth_idx].shape[-2], idx)
            ro = self.unpools[i](ro, down_outs_ro[depth_idx].shape[-2], idx)
            # aggregate is False as we are returning the information to previous out degrees.
            u = self.edge_conv(u, g, cts[depth_idx], aggragating=False)
            ro = self.edge_conv(ro, g, cts[depth_idx], aggragating=False)

            u, ro = self.up_gmps[i](u, ro, g, down_ps[depth_idx])

            u = u.add(down_outs_u[depth_idx])
            ro = ro.add(down_outs_ro[depth_idx])

        return u, ro


class Liquid_GMP(nn.Module):
    """Bistride Graph Message Passing (BSGMP) network for hierarchical graph processing."""

    def __init__(self, unet_depth, latent_dim, hidden_layer, pos_dim):
        """
        Initialize the BSGMP network.

        Parameters
        ----------
        unet_depth : int
            Number of unet depth in the network.
            NOTE this excepts the top level
        latent_dim : int
            Latent dimension for the graph nodes and edges.
        hidden_layer : int
            Number of hidden layers in the MLPs.
        pos_dim : int
            Dimension of the physical position (in Euclidean space).
        """
        super().__init__()
        self.bottom_gmp = Liquid_Graph_Message_Passing(latent_dim, hidden_layer, pos_dim)
        self.down_gmps = nn.ModuleList()
        self.up_gmps = nn.ModuleList()
        self.unpools = nn.ModuleList()
        self.unet_depth = unet_depth
        self.edge_conv = WeightedEdgeConv()
        for _ in range(self.unet_depth):
            self.down_gmps.append(Liquid_Graph_Message_Passing(latent_dim, hidden_layer, pos_dim))
            self.up_gmps.append(Liquid_Graph_Message_Passing(latent_dim, hidden_layer, pos_dim))
            self.unpools.append(Unpool())

    def forward(self, h, m_ids, m_gs, pos):
        """
        Forward pass for the BSGMP network.

        Parameters
        ----------
        h : torch.Tensor
            Node features of shape [B, N, F] or [N, F].
        m_ids : list of torch.Tensor
            Indices for pooling/unpooling nodes at each level.
        m_gs : list of torch.Tensor
            Graph connectivity (edges) at each level.
        pos : torch.Tensor
            Node positional information of shape [B, N, D] or [N, D].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """

        down_outs = []  # to store output features at each level during down pass
        down_ps = []  # to store positional information at each level during down pass
        cts = []  # to store edge weights for convolution at each level

        w = pos.new_ones((pos.shape[-2], 1))  # Initialize weights
        
        # Down pass
        for i in range(self.unet_depth):
            h = self.down_gmps[i](h, m_gs[i], pos)
            down_outs.append(h)
            down_ps.append(pos)

            # Calculate edge weights
            ew, w = self.edge_conv.cal_ew(w, m_gs[i]) # ew: edge weights, w: node weights
            h = self.edge_conv(h, m_gs[i], ew) # aggregate node features via weighted edges
            pos = self.edge_conv(pos, m_gs[i], ew)
            cts.append(ew)

            # Pooling
            if len(h.shape) == 3:
                h = h[:, m_ids[i]]
            elif len(h.shape) == 2:
                h = h[m_ids[i]]

            if len(pos.shape) == 3:
                pos = pos[:, m_ids[i]]
            elif len(pos.shape) == 2:
                pos = pos[m_ids[i]]

            w = w[m_ids[i]]

        # Bottom pass
        h = self.bottom_gmp(h, m_gs[self.unet_depth], pos)

        # Up pass
        for i in range(self.unet_depth):
            depth_idx = self.unet_depth - i - 1
            g, idx = m_gs[depth_idx], m_ids[depth_idx]
            h = self.unpools[i](h, down_outs[depth_idx].shape[-2], idx)
            # aggregate is False as we are returning the information to previous out degrees.
            h = self.edge_conv(h, g, cts[depth_idx], aggragating=False)
            h = self.up_gmps[i](h, g, down_ps[depth_idx])
            h = h.add(down_outs[depth_idx])

        return h


class GSGNN(nn.Module):
    def __init__(self, unet_depth, latent_dim, hidden_layer, pos_dim):
        """
        Initialize the BSGMP network.

        Parameters
        ----------
        unet_depth : int
            Number of unet depth in the network.
            NOTE this excepts the top level
        latent_dim : int
            Latent dimension for the graph nodes and edges.
        hidden_layer : int
            Number of hidden layers in the MLPs.
        pos_dim : int
            Dimension of the physical position (in Euclidean space).
        """
        super().__init__()
        self.bottom_gmp = GS_GMP(latent_dim, hidden_layer, pos_dim)
        self.down_gmps = nn.ModuleList()
        self.up_gmps = nn.ModuleList()
        self.unpools = nn.ModuleList()
        self.unet_depth = unet_depth
        self.edge_conv = WeightedEdgeConv()
        for _ in range(self.unet_depth):
            self.down_gmps.append(GS_GMP(latent_dim, hidden_layer, pos_dim))
            self.up_gmps.append(GS_GMP(latent_dim, hidden_layer, pos_dim))
            self.unpools.append(Unpool())

    def forward(self, u, v, m_ids, m_gs, pos):
        """
        Forward pass for the BSGMP network.

        Parameters
        ----------
        u : torch.Tensor
            Node features of shape [B, N, 1] or [N, 1].
        v : torch.Tensor
            Node features of shape [B, N, 1] or [N, 1].
        m_ids : list of torch.Tensor
            Indices for pooling/unpooling nodes at each level.
        m_gs : list of torch.Tensor
            Graph connectivity (edges) at each level.
        pos : torch.Tensor
            Node positional information of shape [B, N, D] or [N, D].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """

        down_outs_u = []  # to store output u at each level during down pass
        down_outs_v = []  # to store output p at each level during down pass
        down_ps = []  # to store positional information at each level during down pass
        cts = []  # to store edge weights for convolution at each level

        w = pos.new_ones((pos.shape[-2], 1))  # Initialize weights

        # Down pass
        for i in range(self.unet_depth):
            u, v = self.down_gmps[i](u, v, m_gs[i], pos)
            down_outs_u.append(u)
            down_outs_v.append(v)
            down_ps.append(pos)

            # Calculate edge weights
            ew, w = self.edge_conv.cal_ew(w, m_gs[i]) # ew: edge weights, w: node weights
            u = self.edge_conv(u, m_gs[i], ew) # aggregate node features via weighted edges
            v = self.edge_conv(v, m_gs[i], ew) # aggregate node features via weighted edges
            pos = self.edge_conv(pos, m_gs[i], ew)
            cts.append(ew)

            # Pooling
            if len(u.shape) == 3:
                u = u[:, m_ids[i]]
            elif len(u.shape) == 2:
                u = u[m_ids[i]]

            if len(v.shape) == 3:
                v = v[:, m_ids[i]]
            elif len(p.shape) == 2:
                v = v[m_ids[i]]

            if len(pos.shape) == 3:
                pos = pos[:, m_ids[i]]
            elif len(pos.shape) == 2:
                pos = pos[m_ids[i]]

            w = w[m_ids[i]]

        # Bottom pass
        u, v = self.bottom_gmp(u, v, m_gs[self.unet_depth], pos)

        # Up pass
        for i in range(self.unet_depth):
            depth_idx = self.unet_depth - i - 1
            g, idx = m_gs[depth_idx], m_ids[depth_idx]
            
            u = self.unpools[i](u, down_outs_u[depth_idx].shape[-2], idx)
            v = self.unpools[i](v, down_outs_v[depth_idx].shape[-2], idx)
            
            # aggregate is False as we are returning the information to previous out degrees.
            u = self.edge_conv(u, g, cts[depth_idx], aggragating=False)
            v = self.edge_conv(v, g, cts[depth_idx], aggragating=False)

            u, v = self.up_gmps[i](u, v, g, down_ps[depth_idx])

            u = u.add(down_outs_u[depth_idx])
            v = v.add(down_outs_v[depth_idx])

        return u, v


if __name__ == "__main__":
    # Example flat edge list
    flat_edges = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    flat_edges = np.concatenate((flat_edges, flat_edges[::-1]), axis=1)
    num_nodes = 11
    unet_depth = 2
    pos_mesh_x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    pos_mesh_y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    pos_mesh_z = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    pos_mesh = np.vstack((pos_mesh_x, pos_mesh_y, pos_mesh_z)).T

    # Initialize BistrideMultiLayerGraph
    multi_layer_graph = BistrideMultiLayerGraph(flat_edges, unet_depth, num_nodes, pos_mesh)

    # Get multi-layer graphs
    m_gs, m_flat_es, m_ids = multi_layer_graph.get_multi_layer_graphs()

    # Initialize BSGMP
    model = NS_BSGMP(unet_depth, 128, 3, 3)
    # init input node features
    u = torch.ones(num_nodes, 128)
    p = torch.ones(num_nodes, 128)
    # to tensor
    m_ids = [torch.tensor(m_id, dtype=torch.long) for m_id in m_ids]
    m_flat_es = [torch.tensor(m_e, dtype=torch.long) for m_e in m_flat_es]
    pos_mesh = torch.tensor(pos_mesh, dtype=torch.float)
    # one pass
    uh, up = model(u, p, m_ids, m_flat_es, pos_mesh)

    print(uh, up)


