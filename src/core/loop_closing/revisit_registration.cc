#include "core/loop_closing/revisit_registration.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>

#include <Eigen/Eigenvalues>
#include <opencv2/imgproc.hpp>
#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>

#include "utils/pointcloud_utils.h"

namespace lightning::revisit {
namespace {

using Vec3fList = std::vector<Vec3f, Eigen::aligned_allocator<Vec3f>>;

CloudPtr FilterRangeAndVoxel(const CloudPtr& in, float leaf, float min_r = 1.2f, float max_r = 55.0f) {
    CloudPtr filtered(new PointCloudType);
    if (!in || in->empty()) return filtered;
    filtered->reserve(in->size());
    const float r2_min = min_r * min_r;
    const float r2_max = max_r * max_r;
    for (const auto& pt : in->points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        const float r2 = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
        if (r2 < r2_min || r2 > r2_max) continue;
        filtered->points.push_back(pt);
    }
    filtered->width = filtered->points.size();
    filtered->height = 1;
    filtered->is_dense = true;
    if (filtered->empty()) return filtered;
    return VoxelGrid(filtered, leaf);
}

constexpr float kCell = 0.65f;
constexpr int kCenter = 88;

cv::Mat BuildOccupancy(const CloudPtr& cloud, const Mat3f& rot, const Vec3f& trans, Vec3fList& leveled_pts) {
    cv::Mat img = cv::Mat::zeros(2 * kCenter + 1, 2 * kCenter + 1, CV_32F);
    leveled_pts.clear();
    leveled_pts.reserve(cloud->size());
    for (const auto& pt : cloud->points) {
        const Vec3f p = rot * pt.getVector3fMap() + trans;
        if (!p.allFinite()) continue;
        leveled_pts.push_back(p);
        // Exclude flat ground below sensor while retaining curbs, furniture, walls, poles, and facades.
        if (p.z() < -0.2f || p.z() > 15.0f) continue;
        const int row = kCenter + static_cast<int>(std::lround(p.x() / kCell));
        const int col = kCenter + static_cast<int>(std::lround(p.y() / kCell));
        if (row < 0 || col < 0 || row >= img.rows || col >= img.cols) continue;
        float& c = img.at<float>(row, col);
        c = std::min(c + 1.0f, 2.0f);
    }
    cv::GaussianBlur(img, img, cv::Size(5, 5), 0.85);
    return img;
}

bool CoarseAlignMultiYaw(const CloudPtr& tgt, const CloudPtr& src, const Vec3d& up_tgt, const SE3& init_guess,
                         double drift_xy_bound, double drift_z_bound, SE3& out_pose) {
    if (!up_tgt.allFinite() || up_tgt.squaredNorm() < 1e-6) return false;
    const Vec3d up_unit = up_tgt.normalized();
    const Mat3d R_lvl_d = Quatd::FromTwoVectors(up_unit, Vec3d::UnitZ()).toRotationMatrix();
    const Mat3f R_lvl = R_lvl_d.cast<float>();

    Vec3fList tgt_lvl;
    const cv::Mat map_img = BuildOccupancy(tgt, R_lvl, Vec3f::Zero(), tgt_lvl);
    if (tgt_lvl.size() < 40 || cv::sum(map_img)[0] < 25.0) return false;

    // Center the translation search strictly on initial_guess within +-drift_xy_bound.
    // This prevents false teleports in small symmetric indoor rooms while still capturing
    // large multi-meter drift on long outdoor loops.
    const Vec3d t_init_lvl_d = R_lvl_d * init_guess.translation();
    const Vec3f t_init_xy(static_cast<float>(t_init_lvl_d.x()), static_cast<float>(t_init_lvl_d.y()), 0.0f);
    const int pad = std::max(2, static_cast<int>(std::ceil(std::clamp(drift_xy_bound, 2.0, 28.0) / kCell)));
    cv::Mat padded_map;
    cv::copyMakeBorder(map_img, padded_map, pad, pad, pad, pad, cv::BORDER_CONSTANT, 0);

    const std::array<double, 7> yaw_offsets_deg{-18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0};
    double best_score = -1.0;
    Vec3f best_dxy = Vec3f::Zero();
    Mat3d best_R_ts = init_guess.rotationMatrix();
    Vec3fList best_src_lvl;

    for (double dyaw_deg : yaw_offsets_deg) {
        const double dyaw = dyaw_deg * M_PI / 180.0;
        const Mat3d R_yaw = Eigen::AngleAxisd(dyaw, Vec3d::UnitZ()).toRotationMatrix();
        const Mat3d R_ts = R_lvl_d.transpose() * R_yaw * R_lvl_d * init_guess.rotationMatrix();
        Vec3fList src_lvl;
        const cv::Mat scan_img = BuildOccupancy(src, (R_lvl_d * R_ts).cast<float>(), t_init_xy, src_lvl);
        if (src_lvl.size() < 40 || cv::sum(scan_img)[0] < 25.0) continue;

        cv::Mat scores;
        cv::matchTemplate(padded_map, scan_img, scores, cv::TM_CCORR);
        double max_val = 0.0;
        cv::Point peak;
        cv::minMaxLoc(scores, nullptr, &max_val, nullptr, &peak);
        if (max_val > best_score) {
            best_score = max_val;
            best_dxy = Vec3f((peak.y - pad) * kCell, (peak.x - pad) * kCell, 0.0f);
            best_R_ts = R_ts;
            best_src_lvl.swap(src_lvl);
        }
    }

    if (best_score <= 0.0 || best_src_lvl.empty()) return false;

    // Bounded Z histogram voting centered on initial_guess Z (multi-floor safe).
    pcl::PointCloud<pcl::PointXYZ>::Ptr flat_tgt(new pcl::PointCloud<pcl::PointXYZ>);
    flat_tgt->reserve(tgt_lvl.size());
    for (const auto& p : tgt_lvl) flat_tgt->points.emplace_back(p.x(), p.y(), 0.0f);
    flat_tgt->width = flat_tgt->points.size();
    flat_tgt->height = 1;

    pcl::KdTreeFLANN<pcl::PointXYZ> xy_tree;
    xy_tree.setInputCloud(flat_tgt);
    std::vector<int> nn_idx(5);
    std::vector<float> nn_dist2(5);

    constexpr float kZBin = 0.25f;
    const float z_init = static_cast<float>(t_init_lvl_d.z());
    const float z_bound = static_cast<float>(std::max(1.5, drift_z_bound));
    std::map<int, int> z_hist;
    std::map<int, double> z_sum;
    for (const auto& p : best_src_lvl) {
        pcl::PointXYZ q(p.x() + best_dxy.x(), p.y() + best_dxy.y(), 0.0f);
        const int found = xy_tree.nearestKSearch(q, 5, nn_idx, nn_dist2);
        for (int k = 0; k < found; ++k) {
            if (nn_dist2[k] >= 0.90f * 0.90f) break;
            const float z_abs = tgt_lvl[nn_idx[k]].z() - p.z();
            if (std::fabs(z_abs - z_init) <= z_bound) {
                const int bin = static_cast<int>(std::lround(z_abs / kZBin));
                ++z_hist[bin];
                z_sum[bin] += z_abs;
            }
        }
    }
    if (z_hist.empty()) return false;

    int best_bin = 0;
    int best_support = 0;
    for (const auto& kv : z_hist) {
        int support = kv.second;
        auto it_lo = z_hist.find(kv.first - 1);
        auto it_hi = z_hist.find(kv.first + 1);
        if (it_lo != z_hist.end()) support += it_lo->second;
        if (it_hi != z_hist.end()) support += it_hi->second;
        if (support > best_support) {
            best_support = support;
            best_bin = kv.first;
        }
    }
    if (best_support < 20) return false;

    double w_sum = 0.0;
    int cnt = 0;
    for (int b = best_bin - 1; b <= best_bin + 1; ++b) {
        auto it = z_hist.find(b);
        if (it != z_hist.end()) {
            w_sum += z_sum[b];
            cnt += it->second;
        }
    }
    const Vec3d total_lvl(t_init_xy.x() + best_dxy.x(), t_init_xy.y() + best_dxy.y(), w_sum / std::max(1, cnt));
    const Vec3d t_ts = R_lvl_d.transpose() * total_lvl;
    Quatd q_ts(best_R_ts);
    q_ts.normalize();
    out_pose = SE3(q_ts, t_ts);
    return true;
}

struct TargetNormals {
    std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>> normals;
    std::vector<char> valid;
};

TargetNormals EstimatePlanarNormals(const CloudPtr& tgt, const pcl::KdTreeFLANN<PointType>& tree) {
    TargetNormals res;
    const size_t n = tgt->size();
    res.normals.assign(n, Vec3d::Zero());
    res.valid.assign(n, 0);

    std::vector<int> idx(10);
    std::vector<float> dist2(10);
    for (size_t i = 0; i < n; ++i) {
        const int found = tree.nearestKSearch(tgt->points[i], 10, idx, dist2);
        Vec3d mean = Vec3d::Zero();
        int valid_k = 0;
        for (int k = 0; k < found; ++k) {
            if (dist2[k] <= 1.8f * 1.8f) {
                mean += tgt->points[idx[k]].getVector3fMap().cast<double>();
                ++valid_k;
            }
        }
        if (valid_k < 5) continue;
        mean /= valid_k;

        Mat3d cov = Mat3d::Zero();
        for (int k = 0; k < found; ++k) {
            if (dist2[k] <= 1.8f * 1.8f) {
                const Vec3d d = tgt->points[idx[k]].getVector3fMap().cast<double>() - mean;
                cov.noalias() += d * d.transpose();
            }
        }
        cov /= valid_k;

        Eigen::SelfAdjointEigenSolver<Mat3d> eig(cov);
        const Vec3d evals = eig.eigenvalues();
        const double trace = evals[0] + evals[1] + evals[2];
        if (trace < 1e-6) continue;
        // Require a genuine planar patch (rejects scattered foliage and thin poles).
        if (evals[0] < 0.08 * trace && evals[1] > 3.5 * std::max(evals[0], 1e-9)) {
            res.normals[i] = eig.eigenvectors().col(0).normalized();
            res.valid[i] = 1;
        }
    }
    return res;
}

struct OverlapStats {
    double fraction = 0.0;
    double rms = std::numeric_limits<double>::infinity();
};

OverlapStats OneWayOverlap(const CloudPtr& query, const pcl::KdTreeFLANN<PointType>& target_tree, double max_dist) {
    if (!query || query->empty()) return {};
    const float max_d2 = static_cast<float>(max_dist * max_dist);
    std::vector<int> idx(1);
    std::vector<float> dist2(1);
    size_t hits = 0;
    double sq_sum = 0.0;
    for (const auto& pt : query->points) {
        if (target_tree.nearestKSearch(pt, 1, idx, dist2) > 0 && dist2[0] <= max_d2) {
            ++hits;
            sq_sum += dist2[0];
        }
    }
    if (hits < 25) return {};
    return {static_cast<double>(hits) / query->size(), std::sqrt(sq_sum / hits)};
}

RegistrationResult RefineAndVerify(const CloudPtr& tgt_ds, const CloudPtr& src_ds, const CloudPtr& tgt_ov,
                                   const CloudPtr& src_ov, const pcl::KdTreeFLANN<PointType>& tgt_tree,
                                   const pcl::KdTreeFLANN<PointType>& tgt_ov_tree, const TargetNormals& normals,
                                   const Vec3d& up_tgt, const Vec3d& up_src, const SE3& init_guess, const SE3& seed,
                                   double drift_xy_bound, double drift_z_bound, const RegistrationParams& params) {
    RegistrationResult out;
    Mat3d R = seed.rotationMatrix();
    Vec3d t = seed.translation();

    struct Stage {
        double max_dist;
        double huber;
        int max_iters;
    };
    const std::array<Stage, 3> stages{{{2.2, 0.50, 15}, {1.00, 0.25, 18}, {0.50, 0.14, 24}}};

    std::vector<int> nn_idx(1);
    std::vector<float> nn_dist2(1);
    double last_dt = 1e9;
    double last_dang = 1e9;
    int final_inliers = 0;
    Mat3d normal_cov = Mat3d::Zero();
    double normal_wsum = 0.0;

    for (size_t st = 0; st < stages.size(); ++st) {
        const auto& cfg = stages[st];
        const float max_d2 = static_cast<float>(cfg.max_dist * cfg.max_dist);
        for (int iter = 0; iter < cfg.max_iters; ++iter) {
            Mat6d H = Mat6d::Zero();
            Vec6d b = Vec6d::Zero();
            int inliers = 0;
            Mat3d n_cov = Mat3d::Zero();
            double w_sum = 0.0;

            for (const auto& pt : src_ds->points) {
                const Vec3d p = pt.getVector3fMap().cast<double>();
                const Vec3d q = R * p + t;
                PointType q_pt;
                q_pt.x = static_cast<float>(q.x());
                q_pt.y = static_cast<float>(q.y());
                q_pt.z = static_cast<float>(q.z());
                if (tgt_tree.nearestKSearch(q_pt, 1, nn_idx, nn_dist2) <= 0 || nn_dist2[0] > max_d2) continue;

                const int ti = nn_idx[0];
                if (!normals.valid[ti]) continue;

                const Vec3d y = tgt_ds->points[ti].getVector3fMap().cast<double>();
                const Vec3d& n = normals.normals[ti];
                const double r = n.dot(q - y);
                const double abs_r = std::fabs(r);
                if (abs_r > cfg.max_dist) continue;

                const double w = abs_r > cfg.huber ? (cfg.huber / abs_r) : 1.0;
                Vec6d J;
                J.head<3>() = n;
                J.tail<3>() = q.cross(n);

                H.noalias() += w * (J * J.transpose());
                b.noalias() -= w * r * J;
                n_cov.noalias() += w * (n * n.transpose());
                w_sum += w;
                ++inliers;
            }

            if (inliers < 25) {
                out.reject_reason = "few_inliers_icp";
                return out;
            }

            H.diagonal().array() += 1e-3;
            const Vec6d dx = H.ldlt().solve(b);
            if (!dx.allFinite()) {
                out.reject_reason = "nan_step";
                return out;
            }

            const Vec3d d_rho = dx.head<3>();
            const Vec3d d_phi = dx.tail<3>();
            const Mat3d dR = SO3::exp(d_phi).matrix();
            R = dR * R;
            t = dR * t + d_rho;
            Quatd q_norm(R);
            q_norm.normalize();
            R = q_norm.toRotationMatrix();

            last_dt = d_rho.norm();
            last_dang = d_phi.norm();
            final_inliers = inliers;
            normal_cov = n_cov;
            normal_wsum = w_sum;

            if (last_dt < 2e-4 && last_dang < 2e-4) break;
        }
    }

    Quatd q_final(R);
    q_final.normalize();
    const SE3 T_final(q_final, t);
    out.T_target_source = T_final;
    out.planar_inliers = final_inliers;

    // Always populate diagnostic metrics before deciding pass/fail so logs remain informative.
    if (up_tgt.allFinite() && up_src.allFinite() && up_tgt.squaredNorm() > 1e-6 && up_src.squaredNorm() > 1e-6) {
        const double cos_ang = std::clamp(up_tgt.normalized().dot((R * up_src).normalized()), -1.0, 1.0);
        out.gravity_err_deg = std::acos(cos_ang) * 180.0 / M_PI;
    } else {
        out.gravity_err_deg = 0.0;
    }

    if (normal_wsum > 0.0) {
        Eigen::SelfAdjointEigenSolver<Mat3d> eig_info(normal_cov);
        out.normal_info_min_eig = eig_info.eigenvalues()[0];
        out.normal_min_eig = out.normal_info_min_eig / normal_wsum;

        // Horizontal (gravity-orthogonal) 2D normal observability: rejects 1D corridor / single-facade
        // sliding regardless of how much flat ground dominates the vertical normal component.
        const Vec3d up_u = (up_tgt.allFinite() && up_tgt.squaredNorm() > 1e-6) ? up_tgt.normalized() : Vec3d::UnitZ();
        const Mat3d R_lvl = Quatd::FromTwoVectors(up_u, Vec3d::UnitZ()).toRotationMatrix();
        const Mat3d cov_lvl = R_lvl * normal_cov * R_lvl.transpose();
        const Mat2d cov_xy = cov_lvl.topLeftCorner<2, 2>();
        const double tr_xy = cov_xy(0, 0) + cov_xy(1, 1);
        if (tr_xy > 1e-6) {
            Eigen::SelfAdjointEigenSolver<Mat2d> eig_xy(cov_xy);
            out.horiz_info_min_eig = std::max(0.0, eig_xy.eigenvalues()[0]);
            out.horiz_eig_ratio = out.horiz_info_min_eig / tr_xy;
        }
    }

    // Bidirectional overlap on voxelized submaps (bwd restricted to the common <= 22 m sensor footprint
    // where 32-beam inter-ring spacing stays below overlap_dist_th).
    CloudPtr aligned_src(new PointCloudType);
    pcl::transformPointCloud(*src_ov, *aligned_src, T_final.matrix().cast<float>());
    const auto fwd = OneWayOverlap(aligned_src, tgt_ov_tree, params.overlap_dist_th);

    CloudPtr tgt_shared(new PointCloudType);
    tgt_shared->reserve(tgt_ov->size());
    const Vec3f t_f = t.cast<float>();
    constexpr float kSharedRadius2 = 22.0f * 22.0f;
    for (const auto& pt : tgt_ov->points) {
        if ((pt.getVector3fMap() - t_f).squaredNorm() <= kSharedRadius2) {
            tgt_shared->points.push_back(pt);
        }
    }
    tgt_shared->width = tgt_shared->points.size();
    tgt_shared->height = 1;
    tgt_shared->is_dense = true;

    pcl::KdTreeFLANN<PointType> aligned_tree;
    aligned_tree.setInputCloud(aligned_src);
    const auto bwd = OneWayOverlap(tgt_shared->size() >= 30 ? tgt_shared : tgt_ov, aligned_tree, params.overlap_dist_th);

    out.fwd_overlap = fwd.fraction;
    out.bwd_overlap = bwd.fraction;
    out.overlap = std::min(fwd.fraction, bwd.fraction);
    out.inlier_rms = std::max(fwd.rms, bwd.rms);

    if (!R.allFinite() || !t.allFinite()) {
        out.reject_reason = "non_finite";
        return out;
    }
    if (last_dt > 0.06 || last_dang > 0.03) {
        out.reject_reason = "not_converged";
        return out;
    }
    if (final_inliers < params.min_planar_inliers || normal_wsum <= 0.0) {
        out.reject_reason = "few_inliers";
        return out;
    }

    // Drift-bounded correction check relative to initial_guess (prevents symmetric indoor teleports
    // and multi-floor cross-matching while allowing true drift recovery on long loops).
    if (up_tgt.allFinite() && up_tgt.squaredNorm() > 1e-6) {
        const Vec3d up_u = up_tgt.normalized();
        const Vec3d dt_corr = t - init_guess.translation();
        const double dz_corr = std::fabs(dt_corr.dot(up_u));
        const double dxy_corr = (dt_corr - dt_corr.dot(up_u) * up_u).norm();
        if (dxy_corr > drift_xy_bound + 3.0 || dz_corr > drift_z_bound + 1.5) {
            out.reject_reason = "drift_bound";
            return out;
        }
    }

    // Gate 1: IMU gravity Roll/Pitch invariant.
    if (out.gravity_err_deg > params.max_gravity_err_deg) {
        out.reject_reason = "gravity";
        return out;
    }

    // Gate 2: 3D + horizontal 2D geometric observability (rejects flat planes and 1D corridor/facade sliding).
    if (out.normal_info_min_eig < params.min_normal_info_eig || out.normal_min_eig < params.min_normal_eig ||
        out.horiz_info_min_eig < params.min_horiz_info_eig || out.horiz_eig_ratio < params.min_horiz_eig_ratio) {
        out.reject_reason = "degenerate";
        return out;
    }

    // Gate 3: Bidirectional overlap & inlier RMS.
    if (out.fwd_overlap < params.min_fwd_overlap || out.bwd_overlap < params.min_bwd_overlap) {
        out.reject_reason = "low_overlap";
        return out;
    }
    if (out.inlier_rms > params.max_inlier_rms) {
        out.reject_reason = "high_rms";
        return out;
    }

    out.valid = true;
    out.reject_reason = "ok";
    return out;
}

double QualityScore(const RegistrationResult& r) {
    if (!std::isfinite(r.inlier_rms)) return 0.0;
    return (0.6 * r.fwd_overlap + 0.4 * r.bwd_overlap) / std::max(r.inlier_rms, 0.08);
}

}  // namespace

RegistrationResult RegisterRevisit(const CloudPtr& target_submap, const CloudPtr& source_submap,
                                   const Vec3d& up_target, const Vec3d& up_source, const SE3& initial_guess,
                                   double drift_xy_bound, double drift_z_bound, const RegistrationParams& params) {
    RegistrationResult best;
    best.reject_reason = "small_cloud";
    CloudPtr tgt_ds = FilterRangeAndVoxel(target_submap, static_cast<float>(params.voxel_size));
    CloudPtr src_ds = FilterRangeAndVoxel(source_submap, static_cast<float>(params.voxel_size));
    if (tgt_ds->size() < 80 || src_ds->size() < 80) return best;

    CloudPtr tgt_ov = FilterRangeAndVoxel(target_submap, static_cast<float>(params.overlap_voxel_size));
    CloudPtr src_ov = FilterRangeAndVoxel(source_submap, static_cast<float>(params.overlap_voxel_size));
    if (tgt_ov->size() < 50 || src_ov->size() < 50) return best;

    pcl::KdTreeFLANN<PointType> tgt_tree;
    tgt_tree.setInputCloud(tgt_ds);
    const TargetNormals normals = EstimatePlanarNormals(tgt_ds, tgt_tree);

    pcl::KdTreeFLANN<PointType> tgt_ov_tree;
    tgt_ov_tree.setInputCloud(tgt_ov);

    // Try direct initial_guess first: fast and accurate whenever prior drift is within ICP basin.
    best = RefineAndVerify(tgt_ds, src_ds, tgt_ov, src_ov, tgt_tree, tgt_ov_tree, normals, up_target, up_source,
                           initial_guess, initial_guess, drift_xy_bound, drift_z_bound, params);
    if (best.valid && best.fwd_overlap >= 0.55 && best.bwd_overlap >= 0.40 && best.inlier_rms <= 0.24) {
        return best;
    }

    // Run drift-bounded multi-yaw coarse alignment when direct ICP did not find a strong lock.
    if (params.enable_coarse_search) {
        SE3 coarse_pose = initial_guess;
        if (CoarseAlignMultiYaw(tgt_ov, src_ov, up_target, initial_guess, drift_xy_bound, drift_z_bound, coarse_pose)) {
            auto cand = RefineAndVerify(tgt_ds, src_ds, tgt_ov, src_ov, tgt_tree, tgt_ov_tree, normals, up_target,
                                        up_source, initial_guess, coarse_pose, drift_xy_bound, drift_z_bound, params);
            if (cand.valid && (!best.valid || QualityScore(cand) > QualityScore(best))) {
                best = std::move(cand);
            } else if (!best.valid && QualityScore(cand) > QualityScore(best)) {
                best = std::move(cand);
            }
        }
    }
    return best;
}

}  // namespace lightning::revisit
