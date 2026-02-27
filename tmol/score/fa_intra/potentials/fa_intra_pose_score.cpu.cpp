#include <tmol/score/common/device_operations.cpu.impl.hh>
#include <tmol/score/fa_intra/potentials/fa_intra_pose_score.impl.hh>

namespace tmol {
namespace score {
namespace fa_intra {
namespace potentials {

template struct FaIntraPoseScoreDispatch<
    DeviceOperations,
    tmol::Device::CPU,
    float,
    int>;
template struct FaIntraPoseScoreDispatch<
    DeviceOperations,
    tmol::Device::CPU,
    double,
    int>;

template struct FaIntraRotamerScoreDispatch<
    DeviceOperations,
    tmol::Device::CPU,
    float,
    int>;
template struct FaIntraRotamerScoreDispatch<
    DeviceOperations,
    tmol::Device::CPU,
    double,
    int>;

}  // namespace potentials
}  // namespace fa_intra
}  // namespace score
}  // namespace tmol
