#include <tmol/score/common/device_operations.cuda.impl.cuh>
#include <tmol/score/fa_intra/potentials/fa_intra_pose_score.impl.hh>

namespace tmol {
namespace score {
namespace fa_intra {
namespace potentials {

template struct FaIntraPoseScoreDispatch<
    DeviceOperations,
    tmol::Device::CUDA,
    float,
    int>;
template struct FaIntraPoseScoreDispatch<
    DeviceOperations,
    tmol::Device::CUDA,
    double,
    int>;

template struct FaIntraRotamerScoreDispatch<
    DeviceOperations,
    tmol::Device::CUDA,
    float,
    int>;
template struct FaIntraRotamerScoreDispatch<
    DeviceOperations,
    tmol::Device::CUDA,
    double,
    int>;

}  // namespace potentials
}  // namespace fa_intra
}  // namespace score
}  // namespace tmol
