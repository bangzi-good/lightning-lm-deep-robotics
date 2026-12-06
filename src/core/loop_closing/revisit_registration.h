#pragma once

#include <limits>
#include <string>

#include "common/eigen_types.h"
#include "common/point_def.h"

namespace lightning::revisit {

struct RegistrationResult {
    bool valid = false;
    SE3 T_target_source;  // Transforms points from source (kf2) frame into target (kf1) frame
    double overlap = 0.0;
    double fwd_overlap = 0.0;
    double bwd_overlap = 0.0;
    double inlier_rms = std::numeric_limits<double>::infinity();
    double normal_min_eig = 0.0;
    double normal_info_min_eig = 0.0;
    double horiz_eig_ratio = 0.0;
    double horiz_info_min_eig = 0.0;
    double gravity_err_deg = 180.0;
    int planar_inliers = 0;
    std::string reject_reason;
};

struct RegistrationParams {
    double voxel_size = 0.35;
    double overlap_voxel_size = 0.45;
    double overlap_dist_th = 0.65;
    double min_fwd_overlap = 0.40;
    double min_bwd_overlap = 0.28;
    double max_inlier_rms = 0.34;
    double min_normal_eig = 0.035;
    double min_normal_info_eig = 15.0;
    double min_horiz_eig_ratio = 0.16;
    double min_horiz_info_eig = 12.0;
    double max_gravity_err_deg = 8.0;
    int min_planar_inliers = 50;
    bool enable_coarse_search = true;
};

// General 3D coarse-to-fine revisit registration using:
// 1) Gravity-aligned multi-yaw 2D occupancy correlation centered on initial_guess + bounded Z histogram voting,
// 2) Multi-scale SE(3) point-to-plane Huber Gauss-Newton ICP on planar target surfaces,
// 3) Four physical-invariant checks: convergence & drift envelope, gravity Roll/Pitch consistency,
//    3D normal Fisher observability (degeneracy check), and bidirectional overlap/RMS.
RegistrationResult RegisterRevisit(const CloudPtr& target_submap, const CloudPtr& source_submap,
                                   const Vec3d& up_target, const Vec3d& up_source, const SE3& initial_guess,
                                   double drift_xy_bound, double drift_z_bound,
                                   const RegistrationParams& params = RegistrationParams());

}  // namespace lightning::revisit
