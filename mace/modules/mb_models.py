###########################################################################################
# Implementation of MACE models and other models based E(3)-Equivariant MPNNs
# Authors: Ilyes Batatia, Gregor Simm
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np
import torch
from e3nn import o3
from e3nn.util.jit import compile_mode

import les
from mace.modules.embeddings import GenericJointEmbedding
from mace.modules.radial import ZBLBasis
from mace.tools.scatter import scatter_mean, scatter_sum
from mace.tools.torch_tools import get_change_of_basis, spherical_to_cartesian

from .blocks import (
    AtomicEnergiesBlock,
    EquivariantProductBasisBlock,
    InteractionBlock,
    LinearDipolePolarReadoutBlock,
    LinearDipoleReadoutBlock,
    LinearNodeEmbeddingBlock,
    LinearReadoutBlock,
    NonLinearDipolePolarReadoutBlock,
    NonLinearDipoleReadoutBlock,
    NonLinearReadoutBlock,
    RadialEmbeddingBlock,
    ScaleShiftBlock,
)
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
from .models import ScaleShiftMACE


@compile_mode("script")
class MBMACE(ScaleShiftMACE):
    def __init__(
        self,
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
        if kwargs['num_interactions'] == 1:
            hidden_irreps_out = str(kwargs['hidden_irreps'][0])
        else:
            hidden_irreps_out = kwargs['hidden_irreps']
        self.register_buffer(
            "calc_2", torch.tensor(calc_2, dtype=torch.bool)
        )
        self.register_buffer(
            "calc_q", torch.tensor(calc_q, dtype=torch.bool)
        )
        self.register_buffer(
            "qeq", torch.tensor(qeq, dtype=torch.bool)
        )
        self.register_buffer(
            "calc_x", torch.tensor(calc_x, dtype=torch.bool)
        )
        self.register_buffer(
            "sep_x", torch.tensor(sep_x, dtype=torch.bool)
        )
        self.readouts_D = torch.nn.ModuleList()
        self.readouts_kb = torch.nn.ModuleList()
        self.readouts_b = torch.nn.ModuleList()
        if qeq:
            self.readouts_kai = torch.nn.ModuleList()
            self.readouts_eta = torch.nn.ModuleList()
        else:
            self.readouts_q = torch.nn.ModuleList()
        if qeq:
            for read in [
                self.readouts_D,
                self.readouts_kb,
                self.readouts_b,
                self.readouts_kai,
                self.readouts_eta,
            ]:
                if not kwargs['use_last_readout_only']:
                    read.append(
                        LinearReadoutBlock(
                            hidden_irreps_out,
                            o3.Irreps(f"{len(self.heads)}x0e"),
                            kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                            kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                        )
                    )
        if qeq:
            for read in [
                self.readouts_D,
                self.readouts_kb,
                self.readouts_b,
                self.readouts_kai,
                self.readouts_eta,
            ]:
                for i in range(self.num_interactions - 1):
                    if i == self.num_interactions - 2:
                        hidden_irreps_out = str(
                            kwargs['hidden_irreps'][0]
                        )  # Select only scalars for last layer
                    else:
                        hidden_irreps_out = kwargs['hidden_irreps']
                    if i == self.num_interactions - 2:
                        read.append(
                            kwargs['readout_cls'](
                                hidden_irreps_out,
                                (len(self.heads) * kwargs['MLP_irreps']).simplify(),
                                kwargs['gate'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                len(self.heads),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                        )
                    elif not kwargs['use_last_readout_only']:
                        read.append(
                            LinearReadoutBlock(
                                kwargs['hidden_irreps'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                    )
        else:
            for read in [
                self.readouts_D,
                self.readouts_kb,
                self.readouts_b,
                self.readouts_q,
            ]:
                if not kwargs['use_last_readout_only']:
                    read.append(
                        LinearReadoutBlock(
                            hidden_irreps_out,
                            o3.Irreps(f"{len(self.heads)}x0e"),
                            kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                            kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                        )
                    )
                for i in range(self.num_interactions - 1):
                    if i == self.num_interactions - 2:
                        hidden_irreps_out = str(
                            kwargs['hidden_irreps'][0]
                        )  # Select only scalars for last layer
                    else:
                        hidden_irreps_out = kwargs['hidden_irreps']
                    if i == self.num_interactions - 2:
                        read.append(
                            kwargs['readout_cls'](
                                hidden_irreps_out,
                                (len(self.heads) * kwargs['MLP_irreps']).simplify(),
                                kwargs['gate'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                len(self.heads),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                        )
                    elif not kwargs['use_last_readout_only']:
                        read.append(
                            LinearReadoutBlock(
                                kwargs['hidden_irreps'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                    )
        self.TwoBodyPotential = MorsePotentialBlock(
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
                
    def forward(
        self,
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
    ) -> Dict[str, Optional[torch.Tensor]]:
        # Setup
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
        node_Ds_list: List[torch.Tensor] = []
        node_kbs_list: List[torch.Tensor] = []
        node_bs_list: List[torch.Tensor] = []
        if self.qeq:
            node_kais_list: List[torch.Tensor] = []
            node_etas_list: List[torch.Tensor] = []
        else:
            node_qs_list: List[torch.Tensor] = []

        for i, (interaction, product) in enumerate(
            zip(self.interactions, self.products)
        ):
            node_attrs_slice = data["node_attrs"]
            if is_lammps and i > 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats, sc = interaction(
                node_attrs=node_attrs_slice,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=data["edge_index"],
                cutoff=cutoff,
                first_layer=(i == 0),
                lammps_class=lammps_class,
                lammps_natoms=lammps_natoms,
            )
            if is_lammps and i == 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats = product(
                node_feats=node_feats, sc=sc, node_attrs=node_attrs_slice
            )
            node_feats_concat.append(node_feats)

        for i, (
            readout,
            readout_Ds,
            readout_kbs,
            readout_bs,
            ) in enumerate(
            zip(
                self.readouts,
                self.readouts_D,
                self.readouts_kb,
                self.readouts_b,
            )
        ):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es = readout(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_Ds = readout_Ds(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_kbs = readout_kbs(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_bs = readout_bs(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            energy = scatter_sum(self.scale_shift(node_es, node_heads), data["batch"], dim=0, dim_size=num_graphs)
            energies.append(energy)
            if self.calc_x:
                mb_energies.append(energy)
                mb_node_energies_list.append(node_es)
            node_energies_list.append(node_es)
            node_Ds_list.append(node_Ds)
            node_kbs_list.append(node_kbs)
            node_bs_list.append(node_bs)

        if self.qeq:
            for i, (
                readout,
                readout_kais,
                readout_etas,
                ) in enumerate(
                zip(
                    self.readouts,
                    self.readouts_kai,
                    self.readouts_eta,
                )
            ):
                feat_idx = -1 if len(self.readouts) == 1 else i
                node_kais = readout_kais(node_feats_concat[feat_idx], node_heads)[
                    num_atoms_arange, node_heads
                ]
                node_etas = readout_etas(node_feats_concat[feat_idx], node_heads)[
                    num_atoms_arange, node_heads
                ]
                node_kais_list.append(node_kais)
                node_etas_list.append(node_etas)
        else:
            for i, (
                readout,
                readout_qs,
                ) in enumerate(
                zip(
                    self.readouts,
                    self.readouts_q,
                )
            ):
                feat_idx = -1 if len(self.readouts) == 1 else i
                node_qs = readout_qs(node_feats_concat[feat_idx], node_heads)[
                    num_atoms_arange, node_heads
                ]
                node_qs_list.append(node_qs)

            
        pre_node_Ds = torch.sum(torch.stack(node_Ds_list, dim=-1), dim=-1)
        pre_node_kbs = torch.sum(torch.stack(node_kbs_list, dim=-1), dim=-1)
        pre_node_bs = torch.sum(torch.stack(node_bs_list, dim=-1), dim=-1)
        if self.qeq:
            pre_node_kais = torch.sum(torch.stack(node_kais_list, dim=-1), dim=-1)
            pre_node_etas = torch.sum(torch.stack(node_etas_list, dim=-1), dim=-1)
        else:
            node_qs = torch.sum(torch.stack(node_qs_list, dim=-1), dim=-1)

        node_Ds = torch.nn.functional.sigmoid(pre_node_Ds)*10+0.25
        node_kbs = torch.nn.functional.sigmoid(pre_node_kbs)*3.0+0.55
        node_bs = torch.nn.functional.sigmoid(pre_node_bs)*1.5+0.75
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
                Ds=node_Ds,
                kbs=node_kbs,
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
            "node_Ds": node_Ds,
            "node_kbs": node_kbs,
            "node_bs": node_bs,
            "node_Es": node_energy,
            "pre_node_Ds": pre_node_Ds,
            "pre_node_kbs": pre_node_kbs,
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


@compile_mode("script")
class MB2MACE(ScaleShiftMACE):
    def __init__(
        self,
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
        if kwargs['num_interactions'] == 1:
            hidden_irreps_out = str(kwargs['hidden_irreps'][0])
        else:
            hidden_irreps_out = kwargs['hidden_irreps']
        self.register_buffer(
            "calc_2", torch.tensor(calc_2, dtype=torch.bool)
        )
        self.register_buffer(
            "calc_q", torch.tensor(calc_q, dtype=torch.bool)
        )
        self.register_buffer(
            "qeq", torch.tensor(qeq, dtype=torch.bool)
        )
        self.register_buffer(
            "calc_x", torch.tensor(calc_x, dtype=torch.bool)
        )
        self.register_buffer(
            "sep_x", torch.tensor(sep_x, dtype=torch.bool)
        )
        self.readouts_A = torch.nn.ModuleList()
        self.readouts_B = torch.nn.ModuleList()
        self.readouts_lambdaA = torch.nn.ModuleList()
        self.readouts_lambdaB = torch.nn.ModuleList()
        self.readouts_b = torch.nn.ModuleList()
        if qeq:
            self.readouts_kai = torch.nn.ModuleList()
            self.readouts_eta = torch.nn.ModuleList()
        else:
            self.readouts_q = torch.nn.ModuleList()
        if qeq:
            for read in [
                self.readouts_A,
                self.readouts_B,
                self.readouts_lambdaA,
                self.readouts_lambdaB,
                self.readouts_b,
                self.readouts_kai,
                self.readouts_eta,
            ]:
                if not kwargs['use_last_readout_only']:
                    read.append(
                        LinearReadoutBlock(
                            hidden_irreps_out,
                            o3.Irreps(f"{len(self.heads)}x0e"),
                            kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                            kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                        )
                    )
        if qeq:
            for read in [
                self.readouts_A,
                self.readouts_B,
                self.readouts_lambdaA,
                self.readouts_lambdaB,
                self.readouts_b,
                self.readouts_kai,
                self.readouts_eta,
            ]:
                for i in range(self.num_interactions - 1):
                    if i == self.num_interactions - 2:
                        hidden_irreps_out = str(
                            kwargs['hidden_irreps'][0]
                        )  # Select only scalars for last layer
                    else:
                        hidden_irreps_out = kwargs['hidden_irreps']
                    if i == self.num_interactions - 2:
                        read.append(
                            kwargs['readout_cls'](
                                hidden_irreps_out,
                                (len(self.heads) * kwargs['MLP_irreps']).simplify(),
                                kwargs['gate'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                len(self.heads),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                        )
                    elif not kwargs['use_last_readout_only']:
                        read.append(
                            LinearReadoutBlock(
                                kwargs['hidden_irreps'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                    )
        else:
            for read in [
                self.readouts_A,
                self.readouts_B,
                self.readouts_lambdaA,
                self.readouts_lambdaB,
                self.readouts_b,
                self.readouts_q,
            ]:
                if not kwargs['use_last_readout_only']:
                    read.append(
                        LinearReadoutBlock(
                            hidden_irreps_out,
                            o3.Irreps(f"{len(self.heads)}x0e"),
                            kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                            kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                        )
                    )
                for i in range(self.num_interactions - 1):
                    if i == self.num_interactions - 2:
                        hidden_irreps_out = str(
                            kwargs['hidden_irreps'][0]
                        )  # Select only scalars for last layer
                    else:
                        hidden_irreps_out = kwargs['hidden_irreps']
                    if i == self.num_interactions - 2:
                        read.append(
                            kwargs['readout_cls'](
                                hidden_irreps_out,
                                (len(self.heads) * kwargs['MLP_irreps']).simplify(),
                                kwargs['gate'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                len(self.heads),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                        )
                    elif not kwargs['use_last_readout_only']:
                        read.append(
                            LinearReadoutBlock(
                                kwargs['hidden_irreps'],
                                o3.Irreps(f"{len(self.heads)}x0e"),
                                kwargs['cueq_config'] if 'cueq_config' in kwargs else None,
                                kwargs['oeq_config'] if 'oeq_config' in kwargs else None,
                            )
                    )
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
                
    def forward(
        self,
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
    ) -> Dict[str, Optional[torch.Tensor]]:
        # Setup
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

        for i, (interaction, product) in enumerate(
            zip(self.interactions, self.products)
        ):
            node_attrs_slice = data["node_attrs"]
            if is_lammps and i > 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats, sc = interaction(
                node_attrs=node_attrs_slice,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=data["edge_index"],
                cutoff=cutoff,
                first_layer=(i == 0),
                lammps_class=lammps_class,
                lammps_natoms=lammps_natoms,
            )
            if is_lammps and i == 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats = product(
                node_feats=node_feats, sc=sc, node_attrs=node_attrs_slice
            )
            node_feats_concat.append(node_feats)

        for i, (
            readout,
            readout_As,
            readout_Bs,
            readout_lambdaAs,
            readout_lambdaBs,
            readout_bs,
            ) in enumerate(
            zip(
                self.readouts,
                self.readouts_A,
                self.readouts_B,
                self.readouts_lambdaA,
                self.readouts_lambdaB,
                self.readouts_b,
            )
        ):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es = readout(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_As = readout_As(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_Bs = readout_Bs(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_lambdaAs = readout_lambdaAs(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_lambdaBs = readout_lambdaBs(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            node_bs = readout_bs(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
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
            for i, (
                readout,
                readout_kais,
                readout_etas,
                ) in enumerate(
                zip(
                    self.readouts,
                    self.readouts_kai,
                    self.readouts_eta,
                )
            ):
                feat_idx = -1 if len(self.readouts) == 1 else i
                node_kais = readout_kais(node_feats_concat[feat_idx], node_heads)[
                    num_atoms_arange, node_heads
                ]
                node_etas = readout_etas(node_feats_concat[feat_idx], node_heads)[
                    num_atoms_arange, node_heads
                ]
                node_kais_list.append(node_kais)
                node_etas_list.append(node_etas)
        else:
            for i, (
                readout,
                readout_qs,
                ) in enumerate(
                zip(
                    self.readouts,
                    self.readouts_q,
                )
            ):
                feat_idx = -1 if len(self.readouts) == 1 else i
                node_qs = readout_qs(node_feats_concat[feat_idx], node_heads)[
                    num_atoms_arange, node_heads
                ]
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