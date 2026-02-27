import torch

from tmol.score.fa_intra.fa_intra_energy_term import FaIntraEnergyTerm

from tmol.tests.score.common.test_energy_term import EnergyTermTestBase


def test_smoke(default_database, torch_device: torch.device):
    fa_intra_energy = FaIntraEnergyTerm(param_db=default_database, device=torch_device)

    assert fa_intra_energy.device == torch_device


def test_annotate_block_types(
    fresh_default_packed_block_types, default_database, torch_device: torch.device
):
    fa_intra_energy = FaIntraEnergyTerm(param_db=default_database, device=torch_device)

    pbt = fresh_default_packed_block_types
    bt_list = pbt.active_block_types

    for bt in bt_list:
        fa_intra_energy.setup_block_type(bt)
        assert hasattr(bt, "fa_intra_pairs")
        assert hasattr(bt, "fa_intra_pair_conn_wts")
    fa_intra_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "fa_intra_pairs")
    assert hasattr(pbt, "n_fa_intra_pairs")
    assert hasattr(pbt, "fa_intra_pair_conn_wts")
    fa_intra_pairs = pbt.fa_intra_pairs
    fa_intra_energy.setup_packed_block_types(pbt)

    assert pbt.fa_intra_pairs.device == torch_device
    assert (
        pbt.fa_intra_pairs is fa_intra_pairs
    )  # Test to make sure the parameters remain the same instance


class TestFaIntraEnergyTerm(EnergyTermTestBase):
    energy_term_class = FaIntraEnergyTerm

    @classmethod
    def test_whole_pose_scoring_10(cls, ubq_pdb, default_database, torch_device):
        return super().test_whole_pose_scoring_10(
            ubq_pdb, default_database, torch_device, update_baseline=False
        )

    @classmethod
    def test_whole_pose_scoring_jagged(
        cls,
        ubq_pdb,
        default_database,
        torch_device: torch.device,
    ):
        return super().test_whole_pose_scoring_jagged(
            ubq_pdb, default_database, torch_device, update_baseline=False
        )

    @classmethod
    def test_whole_pose_scoring_gradcheck(cls, ubq_pdb, default_database, torch_device):
        resnums = [(0, 4)]
        return super().test_whole_pose_scoring_gradcheck(
            ubq_pdb, default_database, torch_device, resnums=resnums
        )

    @classmethod
    def test_block_scoring_matches_whole_pose_scoring(
        cls, ubq_pdb, default_database, torch_device
    ):
        return super().test_block_scoring_matches_whole_pose_scoring(
            ubq_pdb, default_database, torch_device
        )

    @classmethod
    def test_block_scoring(cls, ubq_pdb, default_database, torch_device):
        resnums = [(0, 4)]
        return super().test_block_scoring(
            ubq_pdb,
            default_database,
            torch_device,
            resnums=resnums,
            update_baseline=False,
        )

    @classmethod
    def test_block_scoring_reweighted_gradcheck(
        cls, ubq_pdb, default_database, torch_device
    ):
        resnums = [(0, 4)]
        return super().test_block_scoring_reweighted_gradcheck(
            ubq_pdb, default_database, torch_device, resnums
        )
