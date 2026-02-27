import numpy
import torch

from tmol.score.atom_type_dependent_term import AtomTypeDependentTerm
from tmol.score.bond_dependent_term import BondDependentTerm
from tmol.score.ljlk.params import LJLKParamResolver

from tmol.database import ParameterDatabase
from tmol.chemical.restypes import RefinedResidueType
from tmol.pose.packed_block_types import PackedBlockTypes
from tmol.pose.pose_stack import PoseStack

from tmol.score.fa_intra.potentials.compiled import (
    fa_intra_pose_scores,
    fa_intra_rotamer_scores,
)


class FaIntraEnergyTerm(AtomTypeDependentTerm, BondDependentTerm):
    def __init__(self, param_db: ParameterDatabase, device: torch.device):
        super(FaIntraEnergyTerm, self).__init__(param_db=param_db, device=device)
        ljlk_param_resolver = LJLKParamResolver.from_database(
            param_db.chemical, param_db.scoring.ljlk, device=device
        )
        self.type_params = ljlk_param_resolver.type_params
        self.global_params = ljlk_param_resolver.global_params
        self.device = device

    @classmethod
    def class_name(cls):
        return "FaIntra"

    @classmethod
    def score_types(cls):
        import tmol.score.terms.fa_intra_creator

        return tmol.score.terms.fa_intra_creator.FaIntraTermCreator.score_types()

    def n_bodies(self):
        return 1

    def setup_block_type(self, block_type: RefinedResidueType):
        super(FaIntraEnergyTerm, self).setup_block_type(block_type)
        if hasattr(block_type, "fa_intra_pairs"):
            return

        n_atoms = block_type.n_atoms
        path_dist = block_type.path_distance
        atom_types = block_type.atom_types

        pairs = []
        conn_wts = []
        for i in range(n_atoms):
            if self.np_is_hydrogen[atom_types[i]]:
                continue
            for j in range(i + 1, n_atoms):
                if self.np_is_hydrogen[atom_types[j]]:
                    continue
                sep = path_dist[i, j]
                if sep >= 4:
                    pairs.append([i, j])
                    conn_wts.append(0.2 if sep == 4 else 1.0)

        if len(pairs) > 0:
            pairs = numpy.array(pairs, dtype=numpy.int32)
            conn_wts = numpy.array(conn_wts, dtype=numpy.float32)
        else:
            pairs = numpy.zeros((0, 2), dtype=numpy.int32)
            conn_wts = numpy.zeros((0,), dtype=numpy.float32)

        setattr(block_type, "fa_intra_pairs", pairs)
        setattr(block_type, "fa_intra_pair_conn_wts", conn_wts)

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes):
        super(FaIntraEnergyTerm, self).setup_packed_block_types(packed_block_types)
        if hasattr(packed_block_types, "fa_intra_pairs"):
            return

        n_types = packed_block_types.n_types
        max_n_pairs = max(
            bt.fa_intra_pairs.shape[0]
            for bt in packed_block_types.active_block_types
        )
        max_n_pairs = max(max_n_pairs, 1)

        n_fa_intra_pairs = numpy.zeros((n_types,), dtype=numpy.int32)
        fa_intra_pairs = numpy.full(
            (n_types, max_n_pairs, 2), -1, dtype=numpy.int32
        )
        fa_intra_pair_conn_wts = numpy.zeros(
            (n_types, max_n_pairs), dtype=numpy.float32
        )

        for i, bt in enumerate(packed_block_types.active_block_types):
            n_p = bt.fa_intra_pairs.shape[0]
            n_fa_intra_pairs[i] = n_p
            if n_p > 0:
                fa_intra_pairs[i, :n_p] = bt.fa_intra_pairs
                fa_intra_pair_conn_wts[i, :n_p] = bt.fa_intra_pair_conn_wts

        setattr(
            packed_block_types,
            "n_fa_intra_pairs",
            torch.tensor(n_fa_intra_pairs, device=self.device),
        )
        setattr(
            packed_block_types,
            "fa_intra_pairs",
            torch.tensor(fa_intra_pairs, device=self.device),
        )
        setattr(
            packed_block_types,
            "fa_intra_pair_conn_wts",
            torch.tensor(fa_intra_pair_conn_wts, device=self.device),
        )

    def setup_poses(self, poses: PoseStack):
        super(FaIntraEnergyTerm, self).setup_poses(poses)

    def get_pose_score_term_function(self):
        return fa_intra_pose_scores

    def get_rotamer_score_term_function(self):
        return fa_intra_rotamer_scores

    def get_score_term_attributes(self, pose_stack):
        pbt = pose_stack.packed_block_types

        def _t(ts):
            return tuple(map(lambda t: t.to(torch.float), ts))

        type_params = torch.stack(
            _t(
                [
                    self.type_params.lj_radius,
                    self.type_params.lj_wdepth,
                ]
            ),
            dim=1,
        )

        global_params = torch.cat(
            _t(
                [
                    self.global_params.lj_hbond_dis,
                    self.global_params.lj_hbond_OH_donor_dis,
                    self.global_params.lj_hbond_hdis,
                ]
            ),
        )

        return [
            pbt.n_fa_intra_pairs,
            pbt.fa_intra_pairs,
            pbt.fa_intra_pair_conn_wts,
            pbt.atom_types,
            type_params,
            global_params,
        ]
