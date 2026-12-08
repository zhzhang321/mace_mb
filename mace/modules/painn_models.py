import torch
import torch.nn.functional as F
from typing import Callable, Dict, Optional, Union, Any, List

import numpy as np
import torch

from e3nn import o3, nn

from mace.tools.scatter import scatter_sum

from .blocks import (
    AtomicEnergiesBlock,
    LinearNodeEmbeddingBlock,
    ScaleShiftBlock,
)
from .painn_blocks import (
    CosineCutoff,
    PaiNNMixing,
    PaiNNInteraction
)
from .radial import GaussianBasis, ZBLBasis
from .utils import (
    compute_dielectric_gradients,
    compute_fixed_charge_dipole,
    compute_fixed_charge_dipole_polar,
    get_atomic_virials_stresses,
    get_edge_vectors_and_lengths,
    get_outputs,
    get_symmetric_displacement,
    prepare_graph,
)

from .mb_blocks import(
    MorsePotentialBlock,
    TersoffPotentialBlock,
    QeQLESBlock,
    DirectLESBlock
)

try:
    from les import Les
except ImportError as exc:
    raise ImportError(
        "Cannot import 'les'. Please install the 'les' library from https://github.com/ChengUCB/les."
    ) from exc

__all__ = ["PaiNN"]


class PaiNN(torch.nn.Module):
    """PaiNN - polarizable interaction neural network

    References:

    .. [#painn1] Schütt, Unke, Gastegger:
       Equivariant message passing for the prediction of tensorial properties and molecular spectra.
       ICML 2021, http://proceedings.mlr.press/v139/schutt21a.html

    """

    def __init__(
        self,
        atomic_inter_scale: float,
        atomic_inter_shift: float,
        num_polynomial_cutoff: int = 6,
        pair_repulsion: bool = False,
        calc_2: bool = False,
        calc_q: bool = False,
        qeq: bool = True,
        compute_bec = False,
        bec_output_index = None,
        calc_x: bool = False,
        sep_x: bool = False,
        num_potential_cutoff_basis = 25,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.register_buffer(
            "calc_2", torch.tensor(calc_2, dtype=torch.bool)
        )
        self.register_buffer(
            "calc_q", torch.tensor(calc_q, dtype=torch.bool)
        )
        self.register_buffer(
            "calc_x", torch.tensor(calc_x, dtype=torch.bool)
        )
        self.register_buffer(
            "qeq", torch.tensor(qeq, dtype=torch.bool)
        )
        self.hidden_irreps = kwargs["hidden_irreps"]
        self.num_interactions = kwargs["num_interactions"]
        self.cutoff_fn = CosineCutoff(kwargs["r_max"])
        self.r_max = kwargs["r_max"]
        self.radial_basis = GaussianBasis(kwargs["r_max"],kwargs["num_radial_basis"])

        if pair_repulsion:
            self.pair_repulsion_fn = ZBLBasis(p=num_polynomial_cutoff)
            self.pair_repulsion = True
        # initialize embeddings
            #nuclear_embedding = nn.Embedding(100, hidden_irreps)
        nuclear_embedding = LinearNodeEmbeddingBlock(
            irreps_in=o3.Irreps([(kwargs["num_elements"], (0, 1))]),
            irreps_out=o3.Irreps([(kwargs["hidden_irreps"], (0, 1))]),
            cueq_config=kwargs["cueq_config"],
        )
        self.embedding = nuclear_embedding

        # initialize filter layers
        self.share_filters = kwargs["shared_filters"]
        if kwargs["shared_filters"]:
            self.filter_net = torch.nn.Linear(self.radial_basis.gaussian_weights.shape[0], 3 * kwargs["hidden_irreps"])
        else:
            self.filter_net = torch.nn.Linear(self.radial_basis.gaussian_weights.shape[0], self.num_interactions * kwargs["hidden_irreps"] * 3)

        # initialize interaction blocks
        if kwargs["shared_interactions"]:
            self.interactions=torch.nn.ModuleList([
                PaiNNInteraction(self.hidden_irreps,kwargs["activation"], avg_num_neighbors=kwargs["avg_num_neighbors"])
            ] * self.num_interactions)
            self.mixing=torch.nn.ModuleList([
                PaiNNMixing(self.hidden_irreps,kwargs["activation"], epsilon=kwargs["epsilon"])
            ] * self.num_interactions)
        else:
            self.interactions=torch.nn.ModuleList([
                PaiNNInteraction(self.hidden_irreps,kwargs["activation"], avg_num_neighbors=kwargs["avg_num_neighbors"]) for _ in range(self.num_interactions)
            ])
            self.mixing=torch.nn.ModuleList([
                PaiNNMixing(self.hidden_irreps,kwargs["activation"], epsilon=kwargs["epsilon"]) for _ in range(self.num_interactions)
            ])
        
        if qeq:
            for read in [
                self.readouts,
                self.readouts_A,
                self.readouts_B,
                self.readouts_lambdaA,
                self.readouts_lambdaB,
                self.readouts_b,
                self.readouts_kai,
                self.readouts_eta,
            ]:
                read = torch.nn.Sequential(
                    torch.nn.Linear(kwargs["hidden_irreps"], max(kwargs["hidden_irreps"]//2, 3)),
                    kwargs["activation"],
                    torch.nn.Linear(max(kwargs["hidden_irreps"]//2, 3), 1)
                )
        else:
            for read in [
                self.readouts,
                self.readouts_A,
                self.readouts_B,
                self.readouts_lambdaA,
                self.readouts_lambdaB,
                self.readouts_b,
                self.readouts_q,
            ]:
                read = torch.nn.Sequential(
                    torch.nn.Linear(kwargs["hidden_irreps"], max(kwargs["hidden_irreps"]//2, 3)),
                    kwargs["activation"],
                    torch.nn.Linear(max(kwargs["hidden_irreps"]//2, 3), 1)
                )
        self.atomic_energies_fn = AtomicEnergiesBlock(kwargs["atomic_energies"])
        self.TwoBodyPotential = TersoffPotentialBlock(
            r_max=self.r_max,
            num_polynomial_cutoff=num_potential_cutoff_basis,
        )
        if qeq:
            self.CoulombPotential = QeQLESBlock(
                compute_bec = compute_bec,
                bec_output_index = bec_output_index,
            )
        else:
            self.CoulombPotential = DirectLESBlock(
                compute_bec = compute_bec,
                bec_output_index = bec_output_index,
            )
        self.scale_shift = ScaleShiftBlock(
            scale=atomic_inter_scale, shift=atomic_inter_shift
        )

    def forward(self,
        data: Dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,
        compute_stress: bool = False,
        compute_displacement: bool = False,
        compute_hessian: bool = False,
        compute_edge_forces: bool = False,
        compute_atomic_stresses: bool = False,
        lammps_mliap: bool = False,
        compute_bec: bool = False,
        ):
        """
        Compute atomic representations/embeddings.

        Args:
            inputs: SchNetPack dictionary of input tensors.

        Returns:
            torch.Tensor: atom-wise representation.
            list of torch.Tensor: intermediate atom-wise representations, if
            return_intermediate=True was used.
        """
        
        ctx = prepare_graph(
            data,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_displacement=compute_displacement,
            lammps_mliap=lammps_mliap,
        )
        is_lammps = ctx.is_lammps
        num_atoms_arange = ctx.num_atoms_arange.to(torch.int64)
        num_graphs = ctx.num_graphs
        displacement = ctx.displacement
        positions = ctx.positions
        vectors = ctx.vectors
        lengths = ctx.lengths
        cell = ctx.cell
        node_heads = ctx.node_heads.to(torch.int64)
        interaction_kwargs = ctx.interaction_kwargs
        lammps_natoms = interaction_kwargs.lammps_natoms
        lammps_class = interaction_kwargs.lammps_class

        # Atomic energies
        node_e0 = self.atomic_energies_fn(data["node_attrs"])[
            num_atoms_arange, node_heads
        ]
        e0 = scatter_sum(
            src=node_e0, index=data["batch"], dim=0, dim_size=num_graphs
        ).to(
            vectors.dtype
        )  # [n_graphs, n_heads]
        # Embeddings
        node_feats = self.node_embedding(data["node_attrs"])
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(
            lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
        )
        if hasattr(self, "pair_repulsion"):
            pair_node_energy = self.pair_repulsion_fn(
                lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
            )
            if is_lammps:
                pair_node_energy = pair_node_energy[: lammps_natoms[0]]
            pair_energy = scatter_sum(
                src=pair_node_energy, index=data["batch"], dim=-1, dim_size=num_graphs
            )  # [n_graphs,]
        else:
            pair_node_energy = torch.zeros_like(node_e0)
            pair_energy = torch.zeros_like(e0)

        if hasattr(self, "joint_embedding"):
            embedding_features: Dict[str, torch.Tensor] = {}
            for name, _ in self.embedding_specs.items():
                embedding_features[name] = data[name]
            node_feats += self.joint_embedding(
                data["batch"],
                embedding_features,
            )
            if hasattr(self, "embedding_readout"):
                embedding_node_energy = self.embedding_readout(
                    node_feats, node_heads
                ).squeeze(-1)
                embedding_energy = scatter_sum(
                    src=embedding_node_energy,
                    index=data["batch"],
                    dim=0,
                    dim_size=num_graphs,
                )
                e0 += embedding_energy

        # Interactions
        energies = [e0, pair_energy]
        mb_energies = [e0, pair_energy]
        mb_nox_energies = [e0, pair_energy]
        node_energies_list = [node_e0, pair_node_energy]
        mb_node_energies_list = [node_e0, pair_node_energy]
        mb_nox_node_energies_list = [node_e0, pair_node_energy]
        node_feats_concat: List[torch.Tensor] = []
        node_As_list: List[torch.Tensor] = []
        node_Bs_list: List[torch.Tensor] = []
        node_lambdaAs_list: List[torch.Tensor] = []
        node_lambdaBs_list: List[torch.Tensor] = []
        node_bs_list: List[torch.Tensor] = []
        if self.qeq:
            node_kais_list: List[torch.Tensor] = []
            node_etas_list: List[torch.Tensor] = []
        else:
            node_qs_list: List[torch.Tensor] = []

        atomic_numbers = data['node_attrs']
        idx_i, idx_j = data['edge_index'][0], data['edge_index'][1]
        n_atoms = data['node_attrs'].shape[0]
        dir_ij,d_ij = get_edge_vectors_and_lengths(
            positions=positions,  # [n_nodes, 3]
            edge_index=data['edge_index'],  # [2, n_edges]
            shifts=data['shifts'],  # [n_edges, 3]
            normalize=True
        )
        phi_ij = self.radial_basis(d_ij)[:,None,:]
        fcut = self.cutoff_fn(d_ij)

        filters = self.filter_net(phi_ij) * fcut[..., None]
        if self.share_filters:
            filter_list = [filters] * self.num_interactions
        else:
            filter_list = torch.split(filters, 3 * self.hidden_irreps, dim=-1)

        # compute initial embeddings
        q = self.embedding(atomic_numbers).unsqueeze(1)
        # compute interaction blocks and update atomic embeddings
        qs = q.shape
        mu = torch.zeros((qs[0], 3, qs[2]), device=q.device)
        for i, (interaction, mixing) in enumerate(zip(self.interactions, self.mixing)):
            q, mu = interaction(q, mu, filter_list[i], dir_ij, idx_i, idx_j, n_atoms)
            q, mu = mixing(q, mu)
        q = q.squeeze(1)
        
        node_As = self.readout_As(q)
        node_Bs = self.readout_Bs(q)
        node_lambdaAs = self.readout_lambdaAs(q)
        node_lambdaBs = self.readout_lambdaBs(q)
        node_bs = self.readout_bs(q)
        node_es = self.readout(q)
        energy = scatter_sum(self.scale_shift(node_es, node_heads), data["batch"], dim=0, dim_size=num_graphs)
        energies.append(energy)
        if self.calc_x:
            mb_energies.append(energy)
            mb_node_energies_list.append(node_es)
        node_energies_list.append(node_es)
        node_As_list.append(node_As)
        node_Bs_list.append(node_Bs)
        node_lambdaAs_list.append(node_lambdaAs)
        node_lambdaBs_list.append(node_lambdaBs)
        node_bs_list.append(node_bs)

        if self.qeq:
            node_kais = self.readout_kais(q)
            node_etas = self.readout_etas(q)
            node_kais_list.append(node_kais)
            node_etas_list.append(node_etas)
        else:
            node_qs = self.readout_qs(q)
            node_qs_list.append(node_qs)
            
            
        pre_node_As = torch.sum(torch.stack(node_As_list, dim=-1), dim=-1)
        pre_node_Bs = torch.sum(torch.stack(node_Bs_list, dim=-1), dim=-1)
        pre_node_lambdaAs = torch.sum(torch.stack(node_lambdaAs_list, dim=-1), dim=-1)
        pre_node_lambdaBs = torch.sum(torch.stack(node_lambdaBs_list, dim=-1), dim=-1)
        pre_node_bs = torch.sum(torch.stack(node_bs_list, dim=-1), dim=-1)
        if self.qeq:
            pre_node_kais = torch.sum(torch.stack(node_kais_list, dim=-1), dim=-1)
            pre_node_etas = torch.sum(torch.stack(node_etas_list, dim=-1), dim=-1)
        else:
            node_qs = torch.sum(torch.stack(node_qs_list, dim=-1), dim=-1)

        node_As = torch.nn.functional.sigmoid(pre_node_As)*5000+100
        node_Bs = torch.nn.functional.sigmoid(pre_node_Bs)*5000+100
        node_lambdaAs = torch.nn.functional.sigmoid(pre_node_lambdaAs)*5+1
        node_lambdaBs = torch.nn.functional.sigmoid(pre_node_lambdaBs)*5+1
        node_bs = torch.nn.functional.sigmoid(pre_node_bs)
        if self.qeq:
            node_kais = torch.nn.functional.sigmoid(pre_node_kais)*20+1
            node_etas = torch.nn.functional.sigmoid(pre_node_etas)*20+1
        else:
            node_qs = node_qs

        if self.calc_2:
            TwoBodyEnergy = self.TwoBodyPotential(
                edge_lengths=lengths,
                node_attrs=data["node_attrs"],
                atomic_numbers=self.atomic_numbers,
                edge_index=data["edge_index"],
                As=node_As,
                Bs=node_Bs,
                lambdaAs=node_lambdaAs,
                lambdaBs=node_lambdaBs,
                bs=node_bs
            )
            TwoBody_energy = scatter_sum(self.scale_shift(TwoBodyEnergy, node_heads), data["batch"], dim=-1, dim_size=num_graphs)
            mb_energies.append(TwoBody_energy)
            if self.sep_x:
                mb_nox_energies.append(TwoBody_energy)

        if self.calc_q:
            if self.qeq:
                Coulomb_energy, charges = self.CoulombPotential(
                    kais=node_kais,
                    etas=node_etas,
                    Qtotal = data["total_charge"],
                    batch=data["batch"],
                    positions=data["positions"],
                    cell=data["cell"],
                    pbc=data["pbc"],
                )
            else:
                Coulomb_energy, charges = self.CoulombPotential(
                    Qs=node_qs,
                    batch=data["batch"],
                    positions=data["positions"],
                    cell=data["cell"],
                    pbc=data["pbc"],
                )
            mb_energies.append(Coulomb_energy)
            if self.sep_x:
                mb_nox_energies.append(Coulomb_energy)
        else:
            if self.qeq:
                charges = None
            else:
                charges = node_qs

        mb_contributions = torch.stack(mb_energies, dim=-1)
        mb_total_energy = torch.sum(mb_contributions, dim=-1)
        if self.sep_x:
            mb_nox_contributions = torch.stack(mb_nox_energies, dim=-1)
            mb_nox_total_energy = torch.sum(mb_nox_contributions, dim=-1)

        contributions = torch.stack(energies, dim=-1)
        total_energy = torch.sum(contributions, dim=-1)
        node_energy = torch.sum(torch.stack(node_energies_list, dim=-1), dim=-1)
        node_feats_out = torch.cat(node_feats_concat, dim=-1)
        if self.sep_x:
            forces, virials, stress, hessian, edge_forces = get_outputs(
                #energy=total_energy,
                energy=mb_total_energy,
                positions=positions,
                displacement=displacement,
                vectors=vectors,
                cell=cell,
                training=True,
                compute_force=compute_force,
                compute_virials=compute_virials,
                compute_stress=compute_stress,
                compute_hessian=compute_hessian,
                compute_edge_forces=compute_edge_forces,
            )
        else:
            forces, virials, stress, hessian, edge_forces = get_outputs(
                #energy=total_energy,
                energy=mb_total_energy,
                positions=positions,
                displacement=displacement,
                vectors=vectors,
                cell=cell,
                training=training,
                compute_force=compute_force,
                compute_virials=compute_virials,
                compute_stress=compute_stress,
                compute_hessian=compute_hessian,
                compute_edge_forces=compute_edge_forces,
            )
        atomic_virials: Optional[torch.Tensor] = None
        atomic_stresses: Optional[torch.Tensor] = None
        if compute_atomic_stresses and edge_forces is not None:
            atomic_virials, atomic_stresses = get_atomic_virials_stresses(
                edge_forces=edge_forces,
                edge_index=data["edge_index"],
                vectors=vectors,
                num_atoms=positions.shape[0],
                batch=data["batch"],
                cell=cell,
            )
        if self.sep_x:
            nox_forces, nox_virials, nox_stress, hessian, edge_forces = get_outputs(
                #energy=total_energy,
                energy=mb_nox_total_energy,
                positions=positions,
                displacement=displacement,
                vectors=vectors,
                cell=cell,
                training=training,
                compute_force=compute_force,
                compute_virials=compute_virials,
                compute_stress=compute_stress,
                compute_hessian=compute_hessian,
                compute_edge_forces=compute_edge_forces,
            )
            nox_atomic_virials: Optional[torch.Tensor] = None
            nox_atomic_stresses: Optional[torch.Tensor] = None
            if compute_atomic_stresses and edge_forces is not None:
                nox_atomic_virials, nox_atomic_stresses = get_atomic_virials_stresses(
                    edge_forces=edge_forces,
                    edge_index=data["edge_index"],
                    vectors=vectors,
                    num_atoms=positions.shape[0],
                    batch=data["batch"],
                    cell=cell,
                )
        output = {
            #"energy": total_energy,
            "energy": mb_total_energy,
            #"node_energy": node_energy,
            "node_energy": TwoBody_energy,
            #"contributions": contributions,
            "contributions": mb_contributions,
            "forces": forces,
            "edge_forces": edge_forces,
            "virials": virials,
            "stress": stress,
            "atomic_virials": atomic_virials,
            "atomic_stresses": atomic_stresses,
            "displacement": displacement,
            "hessian": hessian,
            "node_feats": node_feats_out,
            "node_As": node_As,
            "node_Bs": node_Bs,
            "node_lambdaAs": node_lambdaAs,
            "node_lambdaBs": node_lambdaBs,
            "node_bs": node_bs,
            "node_Es": node_energy,
            "pre_node_As": pre_node_As,
            "pre_node_Bs": pre_node_Bs,
            "pre_node_lambdaAs": pre_node_lambdaAs,
            "pre_node_lambdaBs": pre_node_lambdaBs,
            "pre_node_bs": pre_node_bs,
            "charges": charges,
        }
        if self.qeq:
            output.update({
                "node_kais": node_kais,
                "node_etas": node_etas,
                "pre_node_kais": pre_node_kais,
                "pre_node_etas": pre_node_etas,
            })
        if self.sep_x:
            output.update({
                "nox_energy": mb_nox_total_energy,
                "nox_contributions": mb_nox_contributions,
                "nox_forces": nox_forces,
                "nox_edge_forces": edge_forces,
                "nox_virials": nox_virials,
                "nox_stress": nox_stress,
                "nox_atomic_virials": nox_atomic_virials,
                "nox_atomic_stresses": nox_atomic_stresses,
            })
        return output 