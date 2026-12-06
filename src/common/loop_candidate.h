//
// Created by xiang on 25-3-12.
//

#ifndef LIGHTNING_LOOP_CANDIDATE_H
#define LIGHTNING_LOOP_CANDIDATE_H

#include <string>

#include "common/eigen_types.h"

namespace lightning {

/**
 * 回环检测候选帧
 */
struct LoopCandidate {
    LoopCandidate() {}
    LoopCandidate(uint64_t id1, uint64_t id2) : idx1_(id1), idx2_(id2) {}

    uint64_t idx1_ = 0;
    uint64_t idx2_ = 0;
    SE3 Tij_;

    double ndt_score_ = 0.0;
    double overlap_ = 0.0;
    double inlier_rms_ = 0.0;
    double normal_min_eig_ = 0.0;
    double gravity_err_deg_ = 0.0;
    double max_xy_range_ = 30.0;
    double max_z_range_ = 6.0;
    std::string reject_reason_;
    bool valid_ = false;
};

}  // namespace lightning

#endif  // LIGHTNING_LOOP_CANDIDATE_H
