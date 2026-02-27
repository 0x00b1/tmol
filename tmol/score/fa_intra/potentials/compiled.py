import torch
from tmol.utility.cpp_extension import load, relpaths, modulename, cuda_if_available


load(
    modulename(__name__),
    cuda_if_available(
        relpaths(
            __file__,
            [
                "compiled.ops.cpp",
                "fa_intra_pose_score.cpu.cpp",
                "fa_intra_pose_score.cuda.cu",
            ],
        )
    ),
    is_python_module=False,
)

_ops = getattr(torch.ops, modulename(__name__))

fa_intra_pose_scores = _ops.fa_intra_pose_scores
fa_intra_rotamer_scores = _ops.fa_intra_rotamer_scores
