import torch
from utils import degree, scatter_sum
from torch.nn import Sequential as Seq, Linear, ReLU, LayerNorm


class MLP(torch.nn.Module):
    def __init__(self, input_dim, latent_dim, output_dim, hidden_layers, layer_normalized=True):
        super(MLP, self).__init__()
        modules = []
        for l in range(hidden_layers):
            if l == 0:
                modules.append(Linear(input_dim, latent_dim))
            else:
                modules.append(Linear(latent_dim, latent_dim))
            modules.append(ReLU())
        modules.append(Linear(latent_dim, output_dim))
        if layer_normalized:
            modules.append(LayerNorm(output_dim, elementwise_affine=False))

        self.seq = Seq(*modules)

    def forward(self, x):
        return self.seq(x)


class GMP(torch.nn.Module):
    """The copied Graph Message Passing (GMP) block from BSMS GNN."""

    def __init__(self, latent_dim, hidden_layer, pos_dim):
        """
        Initialize the GMP block.

        Parameters
        ----------
        latent_dim : int
            Dimension of the latent space.
        hidden_layer : int
            Number of hidden layers.
        pos_dim : int
            Dimension of the positional encoding.
        """
        super(GMP, self).__init__()
        self.mlp_node = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)
        edge_info_in_len = 2 * latent_dim + pos_dim + 1
        self.mlp_edge = MLP(edge_info_in_len, latent_dim, latent_dim, hidden_layer)
        self.pos_dim = pos_dim

    def forward(self, x, g, pos):
        """
        Forward pass for GMP block.

        Parameters
        ----------
        x : torch.Tensor
            Input node features of shape [B, N, C] or [N, C].
        g : torch.Tensor
            Graph connectivity (edges) of shape [2, E].
        pos : torch.Tensor
            Node positional information of shape [B, N, pos_dim] or [N, pos_dim].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """
        i, j = g[0], g[1]

        if len(x.shape) == 3:
            B, _, _ = x.shape
            x_i, x_j = x[:, i], x[:, j]
        elif len(x.shape) == 2:
            x_i, x_j = x[i], x[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        if len(pos.shape) == 3:
            pi, pj = pos[:, i], pos[:, j]
        elif len(pos.shape) == 2:
            pi, pj = pos[i], pos[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        dir = pi - pj  # (B, N, pos_dim) or (N, pos_dim)
        norm = torch.norm(dir, dim=-1, keepdim=True)  # (B, N, 1) or (N, 1)
        fiber = torch.cat([dir, norm], dim=-1)  # (B, N, pos_dim+1) or (N, pos_dim+1)
        # below is the cat between fiber and node latent features
        if len(x.shape) == 3 and len(pos.shape) == 2:
            tmp = torch.cat([fiber.unsqueeze(0).repeat(B, 1, 1), x_i, x_j], dim=-1)
        else:
            tmp = torch.cat([fiber, x_i, x_j], dim=-1)
        # get the information flow on the edge
        edge_embedding = self.mlp_edge(tmp) # (B, N, C) or (N, C)
        # sum the edge information to the in node
        aggr_out = scatter_sum(edge_embedding, j, dim=-2, dim_size=x.shape[-2])

        # MLP take input as the cat between x and the aggregated edge information flow
        tmp = torch.cat([x, aggr_out], dim=-1)
        return self.mlp_node(tmp) + x

class NS_GMP(torch.nn.Module):
    def __init__(self, latent_dim, hidden_layer, pos_dim):
        
        super(NS_GMP, self).__init__()
        self.mlp_conv = MLP(2 * latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_pressure = MLP(latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_visc = MLP(latent_dim, latent_dim, latent_dim, hidden_layer)
        self.mlp_update_u = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)  
        self.mlp_update_p = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)  

    def forward(self, u, p, g, pos):
        """
        Forward pass for NS_GMP block.

        Parameters
        ----------
        u : torch.Tensor
            Input node features of shape [B, N, C] or [N, C].
        p : torch.Tensor
            Input node features of shape [B, N, 1] or [N, 1].
        g : torch.Tensor
            Graph connectivity (edges) of shape [2, E].
        pos : torch.Tensor
            Node positional information of shape [B, N, pos_dim] or [N, pos_dim].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """
        i, j = g[0], g[1]

        if len(u.shape) == 3:
            B, _, _ = u.shape
            u_i, u_j = u[:, i], u[:, j]
        elif len(u.shape) == 2:
            u_i, u_j = u[i], u[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")
        
        if len(p.shape) == 3:
            pi, pj = p[:, i], p[:, j]
        elif len(pos.shape) == 2:
            pi, pj = p[i], p[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        if len(pos.shape) == 3:
            posi, posj = pos[:, i], pos[:, j]
        elif len(pos.shape) == 2:
            posi, posj = pos[i], pos[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        dir = posi - posj  # (B, N, pos_dim) or (N, pos_dim)
        norm = torch.norm(dir, dim=-1, keepdim=True)  # (B, N, 1) or (N, 1)
        edge_attr = torch.cat([dir, norm], dim=-1)  # (B, N, pos_dim+1) or (N, pos_dim+1)
        
        # below is the cat between edge_attr and node latent features
        if len(u.shape) == 3 and len(pos.shape) == 2:
            conv_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), u_i, u_j], dim=-1)
        else:
            conv_in = torch.cat([edge_attr, u_i, u_j], dim=-1)

        # convection term
        conv = self.mlp_conv(conv_in)

        # below is the cat between edge_attr and node latent features
        if len(u.shape) == 3 and len(pos.shape) == 2:
            pressure_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), pi - pj], dim=-1)
        else:
            pressure_in = torch.cat([edge_attr, pi - pj], dim=-1)

        # pressure gradient term
        pressure = self.mlp_pressure(pressure_in)

        # viscous term
        visc = self.mlp_visc(u_j - u_i)

        # sum the edge information to the in node
        aggr_out = scatter_sum(conv + pressure + visc, j, dim=-2, dim_size=u.shape[-2])

        # update u and p
        delta_u = self.mlp_update_u(torch.cat([u, aggr_out], dim=-1))
        delta_p = self.mlp_update_p(torch.cat([p, aggr_out], dim=-1))
        
        return u + delta_u, p + delta_p
    

class NS_Block(torch.nn.Module):
    def __init__(self, latent_dim, hidden_layer, pos_dim):
        
        super(NS_Block, self).__init__()
        self.mlp_conv = MLP(2 * latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_pressure = MLP(latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_visc = MLP(latent_dim, latent_dim, latent_dim, hidden_layer)
        self.mlp_update_u = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)  
        self.mlp_update_p = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)  

    def forward(self, u, p, g, pos):
        """
        Forward pass for NS_GMP block.

        Parameters
        ----------
        u : torch.Tensor
            Input node features of shape [B, N, C] or [N, C].
        p : torch.Tensor
            Input node features of shape [B, N, 1] or [N, 1].
        g : torch.Tensor
            Graph connectivity (edges) of shape [2, E].
        pos : torch.Tensor
            Node positional information of shape [B, N, pos_dim] or [N, pos_dim].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """
        i, j = g[0], g[1]

        if len(u.shape) == 3:
            B, _, _ = u.shape
            u_i, u_j = u[:, i], u[:, j]
        elif len(u.shape) == 2:
            u_i, u_j = u[i], u[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")
        
        if len(p.shape) == 3:
            pi, pj = p[:, i], p[:, j]
        elif len(pos.shape) == 2:
            pi, pj = p[i], p[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        if len(pos.shape) == 3:
            posi, posj = pos[:, i], pos[:, j]
        elif len(pos.shape) == 2:
            posi, posj = pos[i], pos[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        dir = posi - posj  # (B, N, pos_dim) or (N, pos_dim)
        norm = torch.norm(dir, dim=-1, keepdim=True)  # (B, N, 1) or (N, 1)
        edge_attr = torch.cat([dir, norm], dim=-1)  # (B, N, pos_dim+1) or (N, pos_dim+1)
        
        # below is the cat between edge_attr and node latent features
        if len(u.shape) == 3 and len(pos.shape) == 2:
            conv_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), u_i, u_j], dim=-1)
        else:
            conv_in = torch.cat([edge_attr, u_i, u_j], dim=-1)

        # convection term
        conv = self.mlp_conv(conv_in)

        # below is the cat between edge_attr and node latent features
        if len(u.shape) == 3 and len(pos.shape) == 2:
            pressure_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), pi - pj], dim=-1)
        else:
            pressure_in = torch.cat([edge_attr, pi - pj], dim=-1)

        # pressure gradient term
        pressure = self.mlp_pressure(pressure_in)

        # viscous term
        visc = self.mlp_visc(u_j - u_i)

        # sum the edge information to the in node
        aggr_out = scatter_sum(conv + pressure + visc, j, dim=-2, dim_size=u.shape[-2])

        # update u and p
        delta_u = self.mlp_update_u(torch.cat([u, aggr_out], dim=-1))
        delta_p = self.mlp_update_p(torch.cat([p, aggr_out], dim=-1))
        
        return delta_u, delta_p


class AD_Block(torch.nn.Module):  # Advection-Diffusion Block
    def __init__(self, latent_dim, hidden_layer, pos_dim):
        super(AD_Block, self).__init__()
        self.mlp_advect = MLP(2 * latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_diffuse = MLP(latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_update_c = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)

    def forward(self, u, c, g, pos):
        i, j = g[0], g[1]

        if len(u.shape) == 3:
            B, _, _ = u.shape
            u_i, u_j = u[:, i], u[:, j]
            c_i, c_j = c[:, i], c[:, j]
        elif len(u.shape) == 2:
            u_i, u_j = u[i], u[j]
            c_i, c_j = c[i], c[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        if len(pos.shape) == 3:
            posi, posj = pos[:, i], pos[:, j]
        elif len(pos.shape) == 2:
            posi, posj = pos[i], pos[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        dir = posi - posj
        norm = torch.norm(dir, dim=-1, keepdim=True)
        edge_attr = torch.cat([dir, norm], dim=-1)

        # Advection: depends on velocity and concentration at nodes
        if len(u.shape) == 3 and len(pos.shape) == 2:
            advect_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), u_i, c_j], dim=-1)
        else:
            advect_in = torch.cat([edge_attr, u_i, c_j], dim=-1)
        advection = self.mlp_advect(advect_in)

        # Diffusion: depends on concentration difference
        if len(u.shape) == 3 and len(pos.shape) == 2:
            diffuse_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), c_j - c_i], dim=-1)
        else:
            diffuse_in = torch.cat([edge_attr, c_j - c_i], dim=-1)
        diffusion = self.mlp_diffuse(diffuse_in)

        # aggregate messages to node i
        aggr_out = scatter_sum(advection + diffusion, j, dim=-2, dim_size=u.shape[-2])

        # update concentration
        delta_c = self.mlp_update_c(torch.cat([c, aggr_out], dim=-1))

        return delta_c


class PDE_GuideMP(torch.nn.Module):
    def __init__(self, latent_dim, hidden_layer, pos_dim):
        
        super(PDE_GuideMP, self).__init__()
        self.NS_Block = NS_Block(latent_dim=latent_dim, hidden_layer=hidden_layer, pos_dim=pos_dim)
        self.AD_Block = AD_Block(latent_dim=latent_dim, hidden_layer=hidden_layer, pos_dim=pos_dim)

    def forward(self, u, p, c, g, pos):
        """
        Forward pass for NS_GMP block.

        Parameters
        ----------
        u : torch.Tensor
            Input node features of shape [B, N, C] or [N, C].
        p : torch.Tensor
            Input node features of shape [B, N, 1] or [N, 1].
        c : torch.Tensor
            Input node features of shape [B, N, 1] or [N, 1].
        g : torch.Tensor
            Graph connectivity (edges) of shape [2, E].
        pos : torch.Tensor
            Node positional information of shape [B, N, pos_dim] or [N, pos_dim].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """
        delta_u, delta_p = self.NS_Block(u, p, g, pos)
        
        delta_c = self.AD_Block(u+delta_u, c, g, pos)
        
        return u + delta_u, p + delta_p, c + delta_c
    

class WeightedEdgeConv(torch.nn.Module):
    """Weighted Edge Convolution layer for transition between layers."""

    def __init__(self, *args):
        super(WeightedEdgeConv, self).__init__()

    def forward(self, x, g, ew, aggragating=True):
        """
        Forward pass for WeightedEdgeConv layer.

        Parameters
        ----------
        x : torch.Tensor
            Input node features of shape [B, N, C] or [N, C].
        g : torch.Tensor
            Graph connectivity (edges) of shape [2, E].
        ew : torch.Tensor
            Edge weights for convolution of shape [E].
        aggragating : bool, optional
            If True, aggregate messages (used in down pass); if False, return messages (used in up pass).

        Returns
        -------
        torch.Tensor
            Aggregated or scattered node features.
        """
        i, j = g[0], g[1]

        if len(x.shape) == 3:
            weighted_info = x[:, i] if aggragating else x[:, j]
        elif len(x.shape) == 2:
            weighted_info = x[i] if aggragating else x[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        weighted_info *= ew.unsqueeze(-1)
        target_index = j if aggragating else i
        aggr_out = scatter_sum(weighted_info, target_index, dim=-2, dim_size=x.shape[-2])

        return aggr_out

    @torch.no_grad()
    def cal_ew(self, w, g):
        """
        Calculate the edge weights for later use in forward.

        Parameters
        ----------
        w : torch.Tensor
            Node weights of shape [N, 1].
        g : torch.Tensor
            Graph connectivity (edges) of shape [2, E].

        Returns
        -------
        tuple
            Edge weights for convolution and aggregated node weights (used for iteratively calculating this in the next layer).
        """
        deg = degree(g[0], dtype=torch.float, num_nodes=w.shape[0])
        normed_w = w.squeeze(-1) / deg
        i, j = g[0], g[1]
        w_to_send = normed_w[i]
        eps = 1e-12
        aggr_w = scatter_sum(w_to_send, j, dim=-1, dim_size=normed_w.size(0)) + eps
        ec = w_to_send / aggr_w[j]

        return ec, aggr_w


class Unpool(torch.nn.Module):
    """Unpooling layer for graph neural networks."""

    def __init__(self, *args):
        super(Unpool, self).__init__()

    def forward(self, h, pre_node_num, idx):
        """
        Forward pass for the unpooling layer.

        Parameters
        ----------
        h : torch.Tensor
            Node features of shape [N, C] or [B, N, C].
        pre_node_num : int
            Number of nodes in the previous upper layer.
        idx : torch.Tensor
            Relative indices (in the previous upper layer) for unpooling of shape [N] or [B, N].

        Returns
        -------
        torch.Tensor
            Unpooled node features of shape [pre_node_num, C] or [B, pre_node_num, C].
        """
        if len(h.shape) == 2:
            new_h = h.new_zeros([pre_node_num, h.shape[-1]])
            new_h[idx] = h
        elif len(h.shape) == 3:
            new_h = h.new_zeros([h.shape[0], pre_node_num, h.shape[-1]])
            new_h[:, idx] = h

        return new_h


class GS_GMP(torch.nn.Module):
    def __init__(self, latent_dim, hidden_layer, pos_dim):
        
        super().__init__()
        self.mlp_delta_u = MLP(2 * latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_delta_v = MLP(2 * latent_dim + pos_dim + 1, latent_dim, latent_dim, hidden_layer)
        self.mlp_uv = MLP(4 * latent_dim, latent_dim, latent_dim, hidden_layer)
        self.u_update = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)
        self.v_update = MLP(2 * latent_dim, latent_dim, latent_dim, hidden_layer)

    def forward(self, u, v, g, pos):
        """
        Forward pass for NS_GMP block.

        Parameters
        ----------
        u : torch.Tensor
            Input node features of shape [B, N, C] or [N, C].
        p : torch.Tensor
            Input node features of shape [B, N, 1] or [N, 1].
        g : torch.Tensor
            Graph connectivity (edges) of shape [2, E].
        pos : torch.Tensor
            Node positional information of shape [B, N, pos_dim] or [N, pos_dim].

        Returns
        -------
        torch.Tensor
            Updated node features.
        """
        i, j = g[0], g[1]

        if len(u.shape) == 3:
            B, _, _ = u.shape
            u_i, u_j = u[:, i], u[:, j]
        elif len(u.shape) == 2:
            u_i, u_j = u[i], u[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")
        
        if len(v.shape) == 3:
            vi, vj = v[:, i], v[:, j]
        elif len(pos.shape) == 2:
            vi, vj = v[i], v[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        if len(pos.shape) == 3:
            posi, posj = pos[:, i], pos[:, j]
        elif len(pos.shape) == 2:
            posi, posj = pos[i], pos[j]
        else:
            raise NotImplementedError("Only implemented for dim 2 and 3")

        dir = posi - posj  # (B, N, pos_dim) or (N, pos_dim)
        norm = torch.norm(dir, dim=-1, keepdim=True)  # (B, N, 1) or (N, 1)
        edge_attr = torch.cat([dir, norm], dim=-1)  # (B, N, pos_dim+1) or (N, pos_dim+1)
        
        # below is the cat between edge_attr and node latent features
        if len(u.shape) == 3 and len(pos.shape) == 2:
            delta_u_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), u_i, u_j], dim=-1)
        else:
            delta_u_in = torch.cat([edge_attr, u_i, u_j], dim=-1)

        # convection term
        delta_u = self.mlp_delta_u(delta_u_in)

        # below is the cat between edge_attr and node latent features
        if len(u.shape) == 3 and len(pos.shape) == 2:
            delta_v_in = torch.cat([edge_attr.unsqueeze(0).repeat(B, 1, 1), vi , vj], dim=-1)
        else:
            delta_v_in = torch.cat([edge_attr, vi , vj], dim=-1)

        # pressure gradient term
        delta_v = self.mlp_delta_v(delta_v_in)

        # uv
        uv = self.mlp_uv(torch.cat([u_i, u_j, vi , vj], dim=-1))

        # sum the edge information to the in node
        aggr_out_u = scatter_sum(delta_u - uv , j, dim=-2, dim_size=u.shape[-2])
        aggr_out_v = scatter_sum(delta_v + uv , j, dim=-2, dim_size=u.shape[-2])

        # update u and p
        update_u = self.u_update(torch.cat([u, aggr_out_u], dim=-1))
        update_v = self.v_update(torch.cat([v, aggr_out_v], dim=-1))
        
        return u + update_u, v + update_v