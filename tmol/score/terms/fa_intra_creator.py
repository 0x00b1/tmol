from tmol.score.terms.term_creator import TermCreator, score_term_creator
from tmol.score.score_types import ScoreType
from tmol.database import ParameterDatabase
import torch


@score_term_creator
class FaIntraTermCreator(TermCreator):
    _score_types = [ScoreType.fa_intra_atr, ScoreType.fa_intra_rep]

    @classmethod
    def create_term(cls, param_db: ParameterDatabase, device: torch.device):
        import tmol.score.fa_intra.fa_intra_energy_term

        return tmol.score.fa_intra.fa_intra_energy_term.FaIntraEnergyTerm(
            param_db, device
        )

    @classmethod
    def score_types(cls):
        return cls._score_types
