from typing import Tuple
import torch
from e3nn.util.jit import compile_mode
import ase.data
from .radial import PolynomialCutoff
from mace.tools.scatter import scatter_sum
try:
    from les import Les
except ImportError as exc:
    raise ImportError(
        "Cannot import 'les'. Please install the 'les' library from https://github.com/ChengUCB/les."
    ) from exc

@compile_mode("script")
class MorsePotentialBlock(torch.nn.Module):
    def __init__(
        self,
        r_max: float,
        num_polynomial_cutoff: int,
        
    ):
        super().__init__()
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                ase.data.covalent_radii,
                dtype=torch.get_default_dtype(),
            ),
        )
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff)
    def forward(
        self,
        edge_lengths: torch.Tensor,
        node_attrs: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_index: torch.Tensor,
        Ds: torch.Tensor,
        kbs: torch.Tensor,
        bs: torch.Tensor
    ) -> torch.Tensor:
        sender = edge_index[0]
        receiver = edge_index[1]
        node_atomic_numbers = atomic_numbers[torch.argmax(node_attrs, dim=1)].unsqueeze(
            -1
        )
        Z_u = node_atomic_numbers[sender].to(torch.int64)
        Z_v = node_atomic_numbers[receiver].to(torch.int64)
        b_u = bs[sender][:,None]
        b_v = bs[receiver][:,None]
        b = b_u * self.covalent_radii[Z_u] + b_v * self.covalent_radii[Z_v]
        D_u = Ds[sender][:,None]
        D_v = Ds[receiver][:,None]
        D = (D_u * D_v) ** 0.5
        kb_u = kbs[sender][:,None]
        kb_v = kbs[receiver][:,None]
        kb = (kb_u * kb_v) ** 0.5
        beta = (kb / 2 / D) ** 0.5
        fexp = torch.exp(-beta * (edge_lengths - b))
        fcut = self.cutoff_fn(edge_lengths)
        E_morse = 0.5 * D * fexp * (fexp - 2) * fcut
        return scatter_sum(
            src = E_morse[:,0],
            index = sender,
            dim = -1,
            dim_size = node_attrs.shape[0]
        )
    
@compile_mode("script")
class TersoffPotentialBlock(torch.nn.Module):
    def __init__(
        self,
        r_max: float,
        num_polynomial_cutoff: int,
        
    ):
        super().__init__()
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                ase.data.covalent_radii,
                dtype=torch.get_default_dtype(),
            ),
        )
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff)
    def forward(
        self,
        edge_lengths: torch.Tensor,
        node_attrs: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_index: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
        lambdaAs: torch.Tensor,
        lambdaBs: torch.Tensor,
        bs: torch.Tensor,
    ) -> torch.Tensor:
        sender = edge_index[0]
        receiver = edge_index[1]
        node_atomic_numbers = atomic_numbers[torch.argmax(node_attrs, dim=1)].unsqueeze(
            -1
        )
        A_u = As[sender][:,None]
        A_v = As[receiver][:,None]
        B_u = Bs[sender][:,None]
        B_v = Bs[receiver][:,None]
        lambdaAs_u = lambdaAs[sender][:,None]
        lambdaAs_v = lambdaAs[receiver][:,None]
        lambdaBs_u = lambdaBs[sender][:,None]
        lambdaBs_v = lambdaBs[receiver][:,None]
        A = (A_u * A_v) ** 0.5
        B = (B_u * B_v) ** 0.5
        lambdaA = (lambdaAs_u * lambdaAs_v) **0.5
        lambdaB = (lambdaBs_u * lambdaBs_v) **0.5
        b = bs[sender][:,None]

        f_R = A * torch.exp(-lambdaA * (edge_lengths))
        f_A = B * torch.exp(-lambdaB * (edge_lengths))
        fcut = self.cutoff_fn(edge_lengths)
        E = fcut * (f_R - b * f_A)
        return scatter_sum(
            src = E[:,0],
            index = sender,
            dim = -1,
            dim_size = node_attrs.shape[0]
        )
    
class QeQLESBlock(torch.nn.Module):
    def __init__(
        self,
        compute_bec = False,
        bec_output_index = None,
    ):
        super().__init__()
        les_arguments = {
            "use_atomwise": False,
            "compute_bec": compute_bec,
            "bec_output_index": bec_output_index,
        }
        self.compute_bec = compute_bec
        self.bec_output_index = bec_output_index
        self.Coulombenergy = Les(les_arguments=les_arguments)

    def forward(
        self,
        kais, etas, Qtotal, batch, positions, cell, pbc,
        compute_bec: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kais_etas = scatter_sum(
            src=kais/etas,
            index=batch,
            dim=-1,
        )
        ones_etas = scatter_sum(
            src=1/etas,
            index=batch,
            dim=-1,
        )
        Q = ((Qtotal[batch] + kais_etas[batch])/ones_etas[batch] - kais)/etas
        cell_les = cell.clone()
        pbc_tensor = pbc.to(device=cell.device)
        no_pbc_mask_cfg = ~pbc_tensor.any(dim=-1)
        no_pbc_mask_rows = no_pbc_mask_cfg.repeat_interleave(3)
        cell_les[no_pbc_mask_rows] = torch.zeros(
            (no_pbc_mask_rows.sum(), 3),
            dtype=cell_les.dtype,
            device=cell_les.device
        )
        
        return self.Coulombenergy(
                latent_charges=Q,
                positions=positions,
                cell=cell_les.view(-1, 3, 3),
                batch=batch,
                compute_energy=True,
                compute_bec=(compute_bec or self.compute_bec),
                bec_output_index=self.bec_output_index,
        )['E_lr'], Q

class DirectLESBlock(torch.nn.Module):
    def __init__(
        self,
        compute_bec = False,
        bec_output_index = None,
    ):
        super().__init__()
        les_arguments = {
            "use_atomwise": False,
            "compute_bec": compute_bec,
            "bec_output_index": bec_output_index,
        }
        self.compute_bec = compute_bec
        self.bec_output_index = bec_output_index
        self.Coulombenergy = Les(les_arguments=les_arguments)

    def forward(
        self,
        Qs, batch, positions, cell, pbc,
        compute_bec: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cell_les = cell.clone()
        pbc_tensor = pbc.to(device=cell.device)
        no_pbc_mask_cfg = ~pbc_tensor.any(dim=-1)
        no_pbc_mask_rows = no_pbc_mask_cfg.repeat_interleave(3)
        cell_les[no_pbc_mask_rows] = torch.zeros(
            (no_pbc_mask_rows.sum(), 3),
            dtype=cell_les.dtype,
            device=cell_les.device
        )
        
        return self.Coulombenergy(
                latent_charges=Qs,
                positions=positions,
                cell=cell_les.view(-1, 3, 3),
                batch=batch,
                compute_energy=True,
                compute_bec=(compute_bec or self.compute_bec),
                bec_output_index=self.bec_output_index,
        )['E_lr'], Qs
    