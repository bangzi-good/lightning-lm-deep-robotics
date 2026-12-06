//
// Created by xiang on 25-4-21.
//

#include "core/loop_closing/loop_closing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include <pcl/common/transforms.h>
#include <pcl/registration/ndt.h>

#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "core/loop_closing/revisit_registration.h"
#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/huber.h"
#include "core/types/edge_se3.h"
#include "core/types/edge_se3_height_prior.h"
#include "core/types/edge_se3_prior.h"
#include "core/types/vertex_se3.h"
#include "io/yaml_io.h"
#include "utils/pointcloud_utils.h"

namespace lightning {
namespace {

Vec3d GravityUpInBody(const Keyframe::Ptr& kf) {
    const Vec3d g_world = kf->GetState().grav_.vec_;
    Vec3d up_world = Vec3d::UnitZ();
    if (g_world.allFinite() && g_world.norm() > 1.0) {
        up_world = -g_world.normalized();
    }
    return (kf->GetLIOPose().so3().inverse() * up_world).normalized();
}

// Maximum-clique solver over a pairwise consistency adjacency matrix.
// Uses exact branch-and-bound for N <= 72 and multi-start greedy clique search for larger N.
std::vector<int> FindMaxClique(const std::vector<std::vector<char>>& adj) {
    const int n = static_cast<int>(adj.size());
    if (n == 0) return {};

    std::vector<int> best;
    if (n <= 72) {
        // Order vertices by descending degree to prune early.
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::vector<int> deg(n, 0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) deg[i] += adj[i][j];
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return deg[a] != deg[b] ? deg[a] > deg[b] : a < b;
        });

        std::vector<int> current;
        int steps = 0;
        constexpr int kMaxSteps = 200000;

        auto expand = [&](auto&& self, const std::vector<int>& cand) -> void {
            if (++steps > kMaxSteps) return;
            if (cand.empty()) {
                if (current.size() > best.size()) best = current;
                return;
            }
            for (size_t idx = 0; idx < cand.size(); ++idx) {
                if (current.size() + (cand.size() - idx) <= best.size()) return;
                const int v = cand[idx];
                current.push_back(v);
                std::vector<int> next_cand;
                next_cand.reserve(cand.size() - idx);
                for (size_t j = idx + 1; j < cand.size(); ++j) {
                    if (adj[v][cand[j]]) next_cand.push_back(cand[j]);
                }
                self(self, next_cand);
                current.pop_back();
                if (steps > kMaxSteps) return;
            }
        };
        expand(expand, order);
        return best;
    }

    // Deterministic degree-seeded greedy clique search for large loop counts.
    std::vector<int> deg(n, 0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) deg[i] += adj[i][j];
    }
    for (int seed = 0; seed < n; ++seed) {
        std::vector<int> clique{seed};
        std::vector<int> cand;
        cand.reserve(n);
        for (int j = 0; j < n; ++j) {
            if (j != seed && adj[seed][j]) cand.push_back(j);
        }
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            return deg[a] != deg[b] ? deg[a] > deg[b] : a < b;
        });
        while (!cand.empty()) {
            const int v = cand.front();
            clique.push_back(v);
            std::vector<int> next_cand;
            for (size_t k = 1; k < cand.size(); ++k) {
                if (adj[v][cand[k]]) next_cand.push_back(cand[k]);
            }
            cand.swap(next_cand);
        }
        if (clique.size() > best.size()) best = std::move(clique);
    }
    return best;
}

}  // namespace

LoopClosing::~LoopClosing() {
    if (options_.online_mode_) {
        kf_thread_.Quit();
    }
}

void LoopClosing::Init(const std::string yaml_path) {
    info_motion_.setIdentity();
    info_motion_.block<3, 3>(0, 0) =
        Mat3d::Identity() * 1.0 / (options_.motion_trans_noise_ * options_.motion_trans_noise_);
    // EdgeSE3 uses quaternion vector part (approx 0.5 * theta).
    const double motion_q = 0.5 * options_.motion_rot_noise_;
    info_motion_.block<3, 3>(3, 3) = Mat3d::Identity() * 1.0 / (motion_q * motion_q);

    info_loops_.setIdentity();
    info_loops_.block<3, 3>(0, 0) = Mat3d::Identity() * 1.0 / (options_.loop_trans_noise_ * options_.loop_trans_noise_);
    const double loop_q = 0.5 * options_.loop_rot_noise_;
    info_loops_.block<3, 3>(3, 3) = Mat3d::Identity() * 1.0 / (loop_q * loop_q);

    if (!yaml_path.empty()) {
        YAML_IO yaml(yaml_path);
        const YAML::Node root = YAML::LoadFile(yaml_path);
        const YAML::Node lc = root["loop_closing"];

        options_.loop_kf_gap_ = yaml.GetValue<int>("loop_closing", "loop_kf_gap");
        options_.loop_retry_kf_gap_ = lc["loop_retry_kf_gap"].as<int>(options_.loop_retry_kf_gap_);
        if (options_.loop_retry_kf_gap_ < 1) throw std::invalid_argument("loop_retry_kf_gap must be positive");
        options_.min_id_interval_ = yaml.GetValue<int>("loop_closing", "min_id_interval");
        options_.closest_id_th_ = yaml.GetValue<int>("loop_closing", "closest_id_th");
        options_.max_range_ = yaml.GetValue<double>("loop_closing", "max_range");
        options_.ndt_score_th_ = yaml.GetValue<double>("loop_closing", "ndt_score_th");
        options_.with_height_ = yaml.GetValue<bool>("loop_closing", "with_height");
        options_.optimize_on_every_keyframe_ =
            lc["optimize_on_every_keyframe"].as<bool>(options_.optimize_on_every_keyframe_);
        options_.min_loop_arc_ = lc["min_loop_arc"].as<double>(options_.min_loop_arc_);
        options_.verify_revisits_ = lc["verify_revisits"].as<bool>(options_.verify_revisits_);
        options_.submap_half_size_ = lc["submap_half_size"].as<int>(options_.submap_half_size_);
        options_.query_submap_size_ = lc["query_submap_size"].as<int>(options_.query_submap_size_);
        options_.max_candidates_per_kf_ = lc["max_candidates_per_kf"].as<int>(options_.max_candidates_per_kf_);
    }

    if (options_.online_mode_) {
        LOG(INFO) << "loop closing module is running in online mode";
        kf_thread_.SetProcFunc([this](Keyframe::Ptr kf) { HandleKF(kf); });
        kf_thread_.SetName("handle loop closure");
        kf_thread_.SetMaxSize(std::numeric_limits<size_t>::max());
        kf_thread_.Start();
    }
}

void LoopClosing::AddKF(Keyframe::Ptr kf) {
    if (options_.online_mode_) {
        kf_thread_.AddMessage(kf);
    } else {
        HandleKF(kf);
    }
}

void LoopClosing::HandleKF(Keyframe::Ptr kf) {
    if (kf == last_kf_) {
        return;
    }

    cur_kf_ = kf;
    if (last_kf_ != nullptr) {
        const SE3 delta = last_kf_->GetLIOPose().inverse() * kf->GetLIOPose();
        kf->SetOptPose(last_kf_->GetOptPose() * delta);
        kf_path_len_.push_back(kf_path_len_.back() + delta.translation().norm());
    } else {
        kf->SetOptPose(kf->GetLIOPose());
        kf_path_len_.push_back(0.0);
    }
    all_keyframes_.emplace_back(kf);

    DetectLoopCandidates();

    if (options_.verbose_ && !candidates_.empty()) {
        LOG(INFO) << "lc: get kf " << cur_kf_->GetID() << " candi: " << candidates_.size();
    }

    ComputeLoopCandidates();
    PoseOptimization();

    last_kf_ = kf;
}

void LoopClosing::DetectLoopCandidates() {
    candidates_.clear();

    const int cur_idx = static_cast<int>(all_keyframes_.size()) - 1;
    if (cur_idx < options_.closest_id_th_) {
        return;
    }

    if (last_loop_kf_ && (cur_kf_->GetID() - last_loop_kf_->GetID()) < static_cast<uint64_t>(options_.loop_kf_gap_)) {
        return;
    }
    if (last_attempt_kf_ &&
        (cur_kf_->GetID() - last_attempt_kf_->GetID()) < static_cast<uint64_t>(options_.loop_retry_kf_gap_)) {
        return;
    }

    const Vec3d cur_pos = cur_kf_->GetOptPose().translation();
    const double cur_arc = kf_path_len_[cur_idx];

    struct MatchHit {
        int idx = -1;
        double dist2d = 0.0;
        double max_xy = 0.0;
        double max_z = 0.0;
    };

    // Group in-range historical keyframes by temporal segment (min_id_interval_) and pick
    // the spatially closest keyframe inside each segment rather than the first boundary frame.
    std::vector<MatchHit> segment_bests;
    MatchHit active_best;
    int segment_last_idx = -1;

    const int max_hist = cur_idx - options_.closest_id_th_;
    for (int i = 0; i <= max_hist; ++i) {
        const double arc = cur_arc - kf_path_len_[i];
        if (arc < options_.min_loop_arc_) {
            continue;
        }

        const Vec3d dp = cur_pos - all_keyframes_[i]->GetOptPose().translation();
        const double t2d = dp.head<2>().norm();
        const double dz = std::fabs(dp.z());

        const double max_xy = std::min(options_.max_range_, std::max(8.0, 0.08 * arc));
        const double max_z = std::clamp(0.03 * arc, 1.5, 12.0);
        if (t2d > max_xy || dz > max_z) {
            continue;
        }

        const double drift_xy = std::min(options_.max_range_, std::max(2.5, 0.08 * arc));
        const double drift_z = std::clamp(0.03 * arc, 1.5, 12.0);

        if (active_best.idx >= 0 && (i - segment_last_idx) > options_.min_id_interval_) {
            segment_bests.push_back(active_best);
            active_best = MatchHit{};
        }
        if (active_best.idx < 0 || t2d < active_best.dist2d) {
            active_best = MatchHit{i, t2d, drift_xy, drift_z};
        }
        segment_last_idx = i;
    }
    if (active_best.idx >= 0) {
        segment_bests.push_back(active_best);
    }

    if (segment_bests.empty()) {
        return;
    }

    std::sort(segment_bests.begin(), segment_bests.end(),
              [](const MatchHit& a, const MatchHit& b) { return a.dist2d < b.dist2d; });

    const int max_keep = std::max(1, options_.max_candidates_per_kf_);
    for (const auto& hit : segment_bests) {
        if (static_cast<int>(candidates_.size()) >= max_keep) break;
        const auto kf1 = all_keyframes_[hit.idx];
        LoopCandidate c(kf1->GetID(), cur_kf_->GetID());
        c.Tij_ = kf1->GetOptPose().inverse() * cur_kf_->GetOptPose();
        c.max_xy_range_ = hit.max_xy;
        c.max_z_range_ = hit.max_z;
        candidates_.emplace_back(c);
    }

    if (!candidates_.empty()) {
        last_attempt_kf_ = cur_kf_;
    }

    if (options_.verbose_ && !candidates_.empty()) {
        LOG(INFO) << "lc candi: " << candidates_.size();
    }
}

void LoopClosing::ComputeLoopCandidates() {
    if (candidates_.empty()) {
        return;
    }

    std::vector<LoopCandidate> succ_candidates;
    for (auto& c : candidates_) {
        if (options_.verify_revisits_) {
            ComputeForCandidate(c);
            LOG(INFO) << "candi " << c.idx1_ << ", " << c.idx2_ << " valid=" << c.valid_ << " reason=" << c.reject_reason_
                      << " ov=" << c.overlap_ << " rms=" << c.inlier_rms_ << " eig=" << c.normal_min_eig_
                      << " grav=" << c.gravity_err_deg_;
            if (c.valid_) {
                succ_candidates.emplace_back(c);
            }
        } else {
            ComputeForCandidateLegacyNDT(c);
            LOG(INFO) << "candi " << c.idx1_ << ", " << c.idx2_ << " s: " << c.ndt_score_;
            if (c.ndt_score_ > options_.ndt_score_th_) {
                c.valid_ = true;
                succ_candidates.emplace_back(c);
            }
        }
    }

    // Keep the highest-overlap verified match per distinct temporal neighborhood to avoid
    // over-weighting redundant overlapping constraints on the same keyframe.
    std::sort(succ_candidates.begin(), succ_candidates.end(),
              [](const LoopCandidate& a, const LoopCandidate& b) { return a.overlap_ > b.overlap_; });
    std::vector<LoopCandidate> filtered;
    for (const auto& sc : succ_candidates) {
        bool near_existing = false;
        for (const auto& kept : filtered) {
            if (std::abs(static_cast<int>(sc.idx1_) - static_cast<int>(kept.idx1_)) <= options_.min_id_interval_) {
                near_existing = true;
                break;
            }
        }
        if (!near_existing) {
            filtered.push_back(sc);
        }
    }

    if (options_.verbose_) {
        LOG(INFO) << "success: " << filtered.size() << "/" << candidates_.size();
    }

    candidates_.swap(filtered);
}

void LoopClosing::ComputeForCandidate(LoopCandidate& c) {
    LOG(INFO) << "aligning " << c.idx1_ << " with " << c.idx2_;
    c.valid_ = false;
    c.ndt_score_ = 0.0;

    if (c.idx1_ >= all_keyframes_.size() || c.idx2_ >= all_keyframes_.size() || c.idx1_ >= c.idx2_) {
        return;
    }

    auto kf1 = all_keyframes_.at(c.idx1_);
    auto kf2 = all_keyframes_.at(c.idx2_);

    const int id1 = static_cast<int>(c.idx1_);
    const int id2 = static_cast<int>(c.idx2_);
    const int safety_gap = std::max(8, options_.closest_id_th_ / 2);

    // Compact target submap in kf1 IMU body frame using locally consistent LIO relative poses
    // and each keyframe's LiDAR-to-IMU extrinsic T_I_L (kf->GetCloud() is in LiDAR coordinates).
    const int tgt_lo = std::max(0, id1 - options_.submap_half_size_);
    const int tgt_hi = std::min({static_cast<int>(all_keyframes_.size()) - 1, id1 + options_.submap_half_size_,
                                 id2 - safety_gap});
    CloudPtr target_submap(new PointCloudType);
    const SE3 T_1w = kf1->GetLIOPose().inverse();
    for (int id = tgt_lo; id <= tgt_hi; ++id) {
        CloudPtr cloud = all_keyframes_[id]->GetCloud();
        if (!cloud || cloud->empty()) continue;
        const SE3 T_1k = T_1w * all_keyframes_[id]->GetLidarPose(false);
        CloudPtr cloud_trans(new PointCloudType);
        pcl::transformPointCloud(*cloud, *cloud_trans, T_1k.matrix().cast<float>());
        *target_submap += *cloud_trans;
    }

    // Compact causal query submap in kf2 IMU body frame (fills reverse-viewpoint occlusions with zero lookahead).
    const int qry_lo = std::max(tgt_hi + 2, id2 - std::max(1, options_.query_submap_size_) + 1);
    CloudPtr source_submap(new PointCloudType);
    const SE3 T_2w = kf2->GetLIOPose().inverse();
    for (int id = qry_lo; id <= id2; ++id) {
        CloudPtr cloud = all_keyframes_[id]->GetCloud();
        if (!cloud || cloud->empty()) continue;
        const SE3 T_2k = T_2w * all_keyframes_[id]->GetLidarPose(false);
        CloudPtr cloud_trans(new PointCloudType);
        pcl::transformPointCloud(*cloud, *cloud_trans, T_2k.matrix().cast<float>());
        *source_submap += *cloud_trans;
    }

    if (target_submap->empty() || source_submap->empty()) {
        return;
    }

    const Vec3d up1 = GravityUpInBody(kf1);
    const Vec3d up2 = GravityUpInBody(kf2);
    const SE3 init_guess = kf1->GetOptPose().inverse() * kf2->GetOptPose();

    revisit::RegistrationParams reg_params;
    const auto res = revisit::RegisterRevisit(target_submap, source_submap, up1, up2, init_guess, c.max_xy_range_,
                                              c.max_z_range_, reg_params);
    c.overlap_ = res.overlap;
    c.inlier_rms_ = res.inlier_rms;
    c.normal_min_eig_ = res.normal_min_eig;
    c.gravity_err_deg_ = res.gravity_err_deg;
    c.reject_reason_ = res.reject_reason;
    c.valid_ = res.valid;
    if (res.valid) {
        c.Tij_ = res.T_target_source;
        c.ndt_score_ = std::max(options_.ndt_score_th_ + 0.01, res.overlap);
    }
}

void LoopClosing::ComputeForCandidateLegacyNDT(LoopCandidate& c) {
    LOG(INFO) << "aligning " << c.idx1_ << " with " << c.idx2_;
    auto kf1 = all_keyframes_.at(c.idx1_);
    auto kf2 = all_keyframes_.at(c.idx2_);

    const int id1 = static_cast<int>(c.idx1_);
    const int id2 = static_cast<int>(c.idx2_);
    const int safety_gap = std::max(8, options_.closest_id_th_ / 2);
    const int tgt_lo = std::max(0, id1 - 20);
    const int tgt_hi = std::min({static_cast<int>(all_keyframes_.size()) - 1, id1 + 20, id2 - safety_gap});

    CloudPtr submap_kf1(new PointCloudType);
    for (int id = tgt_lo; id <= tgt_hi; id += 2) {
        CloudPtr cloud = all_keyframes_[id]->GetCloud();
        if (!cloud || cloud->empty()) continue;
        const SE3 T_wl = all_keyframes_[id]->GetLidarPose(false);
        CloudPtr cloud_trans(new PointCloudType);
        pcl::transformPointCloud(*cloud, *cloud_trans, T_wl.matrix().cast<float>());
        *submap_kf1 += *cloud_trans;
    }

    CloudPtr submap_kf2 = kf2->GetCloud();
    if (submap_kf1->empty() || !submap_kf2 || submap_kf2->empty()) {
        c.ndt_score_ = 0;
        return;
    }

    Mat4f Tw2 = kf2->GetLidarPose(false).matrix().cast<float>();
    CloudPtr output(new PointCloudType);
    std::vector<double> res{10.0, 5.0, 2.0, 1.0};

    for (auto& r : res) {
        pcl::NormalDistributionsTransform<PointType, PointType> ndt;
        ndt.setTransformationEpsilon(0.05);
        ndt.setStepSize(0.7);
        ndt.setMaximumIterations(40);
        ndt.setResolution(r);
        auto rough_map1 = VoxelGrid(submap_kf1, r * 0.1);
        auto rough_map2 = VoxelGrid(submap_kf2, r * 0.1);
        ndt.setInputTarget(rough_map1);
        ndt.setInputSource(rough_map2);
        ndt.align(*output, Tw2);
        Tw2 = ndt.getFinalTransformation();
        c.ndt_score_ = ndt.getTransformationProbability();
    }

    Mat4d T = Tw2.cast<double>();
    Quatd q(T.block<3, 3>(0, 0));
    q.normalize();
    Vec3d t = T.block<3, 1>(0, 3);
    c.Tij_ = kf1->GetLIOPose().inverse() * SE3(q, t) * kf2->GetState().ImuFromLidar().inverse();
    c.overlap_ = c.ndt_score_;
    c.inlier_rms_ = 0.2;
    c.normal_min_eig_ = 0.1;
}

Mat6d LoopClosing::ComputeOdomInfo(const SE3& rel_motion) const {
    const double ds = rel_motion.translation().norm();
    const double da = rel_motion.so3().log().norm();

    const double sigma_xy = std::max(0.03, 0.025 * ds + 0.02 * da);
    const double sigma_z = std::max(0.025, 0.020 * ds + 0.02 * da);
    // IMU gravity tightly bounds local roll/pitch; yaw drifts smoothly with distance and turns
    // without turning sharp building corners into soft hinges.
    const double sigma_rp = std::max(0.0025, 0.0015 * ds + 0.012 * da);
    const double sigma_yaw = std::max(0.0045, 0.0030 * ds + 0.025 * da);

    // EdgeSE3 rotational error is the quaternion vector part (approx 0.5 * theta).
    const double q_rp = 0.5 * sigma_rp;
    const double q_yaw = 0.5 * sigma_yaw;

    Mat6d info = Mat6d::Zero();
    info(0, 0) = 1.0 / (sigma_xy * sigma_xy);
    info(1, 1) = 1.0 / (sigma_xy * sigma_xy);
    info(2, 2) = 1.0 / (sigma_z * sigma_z);
    info(3, 3) = 1.0 / (q_rp * q_rp);
    info(4, 4) = 1.0 / (q_rp * q_rp);
    info(5, 5) = 1.0 / (q_yaw * q_yaw);
    return info;
}

Mat6d LoopClosing::ComputeLoopInfo(const LoopRecord& rec) const {
    const double sigma_t = std::clamp(0.45 * rec.inlier_rms, 0.05, 0.12);
    const double sigma_rot = std::clamp(0.45 * rec.inlier_rms / 15.0, 0.004, 0.012);
    const double q_rot = 0.5 * sigma_rot;

    Mat6d info = Mat6d::Zero();
    info(0, 0) = 1.0 / (sigma_t * sigma_t);
    info(1, 1) = 1.0 / (sigma_t * sigma_t);
    info(2, 2) = 1.0 / (sigma_t * sigma_t);
    info(3, 3) = 1.0 / (q_rot * q_rot);
    info(4, 4) = 1.0 / (q_rot * q_rot);
    info(5, 5) = 1.0 / (q_rot * q_rot);
    return info;
}

std::vector<bool> LoopClosing::SelectConsistentLoops() const {
    std::vector<int> eligible;
    eligible.reserve(loop_records_.size());
    for (size_t i = 0; i < loop_records_.size(); ++i) {
        if (!loop_records_[i].permanently_rejected) {
            eligible.push_back(static_cast<int>(i));
        }
    }

    std::vector<bool> selected(loop_records_.size(), false);
    const int m = static_cast<int>(eligible.size());
    if (m == 0) return selected;
    if (m == 1) {
        selected[eligible[0]] = true;
        return selected;
    }

    std::vector<std::vector<char>> adj(m, std::vector<char>(m, 0));
    for (int a = 0; a < m; ++a) {
        const auto& la = loop_records_[eligible[a]];
        const SE3& lio_ia = all_keyframes_[la.idx1]->GetLIOPose();
        const SE3& lio_ja = all_keyframes_[la.idx2]->GetLIOPose();
        for (int b = a + 1; b < m; ++b) {
            const auto& lb = loop_records_[eligible[b]];
            const SE3& lio_ib = all_keyframes_[lb.idx1]->GetLIOPose();
            const SE3& lio_jb = all_keyframes_[lb.idx2]->GetLIOPose();

            const SE3 T_cycle = la.Tij * (lio_ja.inverse() * lio_jb) * lb.Tij.inverse() * (lio_ib.inverse() * lio_ia);
            const double dt = T_cycle.translation().norm();
            const double dr_deg = T_cycle.so3().log().norm() * 180.0 / M_PI;

            const double arc_cycle = std::fabs(kf_path_len_[la.idx1] - kf_path_len_[lb.idx1]) +
                                     std::fabs(kf_path_len_[la.idx2] - kf_path_len_[lb.idx2]);
            const double tol_t = 0.8 + 0.045 * arc_cycle;
            const double tol_r = std::min(35.0, 2.5 + 0.035 * arc_cycle);

            if (dt <= tol_t && dr_deg <= tol_r) {
                adj[a][b] = 1;
                adj[b][a] = 1;
            }
        }
    }

    const auto clique = FindMaxClique(adj);
    if (clique.size() >= 2) {
        for (int idx : clique) {
            selected[eligible[idx]] = true;
        }
    } else {
        // No mutually consistent pair yet: keep only the highest-overlap verified loop.
        int best_e = eligible[0];
        for (int idx : eligible) {
            if (loop_records_[idx].overlap > loop_records_[best_e].overlap) {
                best_e = idx;
            }
        }
        selected[best_e] = true;
    }
    return selected;
}

bool LoopClosing::SolvePoseGraph(int max_iters, double eps_chi2, bool allow_rejection) {
    if (all_keyframes_.size() < 2) {
        return false;
    }

    const auto selected = SelectConsistentLoops();
    int num_selected = 0;
    for (size_t i = 0; i < loop_records_.size(); ++i) {
        loop_records_[i].active = selected[i];
        if (selected[i]) ++num_selected;
    }
    if (num_selected == 0 && !options_.with_height_) {
        return false;
    }

    auto run_solve = [&](double huber_delta, int iters,
                         std::vector<std::pair<size_t, std::shared_ptr<miao::EdgeSE3>>>& active_loop_edges,
                         std::vector<std::shared_ptr<miao::VertexSE3>>& verts) -> bool {
        miao::OptimizerConfig config(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                     miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
        config.incremental_mode_ = false;
        config.parallel_ = false;
        config.eps_chi2_ = eps_chi2;
        auto opt = miao::SetupOptimizer<6, 3>(config);

        verts.clear();
        verts.reserve(all_keyframes_.size());
        for (size_t i = 0; i < all_keyframes_.size(); ++i) {
            auto v = std::make_shared<miao::VertexSE3>();
            v->SetId(static_cast<int>(i));
            v->SetEstimate(all_keyframes_[i]->GetOptPose());
            opt->AddVertex(v);
            verts.push_back(v);
        }

        // Gauge anchor on keyframe 0 (compatible with all miao modes).
        {
            auto anchor = std::make_shared<miao::EdgeSE3Prior>();
            anchor->SetVertex(0, verts[0]);
            anchor->SetMeasurement(all_keyframes_[0]->GetLIOPose());
            anchor->SetInformation(Mat6d::Identity() * 1e6);
            opt->AddEdge(anchor);
        }

        // Sequential odometry edges k-1 -> k (never duplicate vertex pairs).
        for (size_t i = 1; i < all_keyframes_.size(); ++i) {
            auto e = std::make_shared<miao::EdgeSE3>();
            e->SetVertex(0, verts[i - 1]);
            e->SetVertex(1, verts[i]);
            const SE3 motion = all_keyframes_[i - 1]->GetLIOPose().inverse() * all_keyframes_[i]->GetLIOPose();
            e->SetMeasurement(motion);
            e->SetInformation(ComputeOdomInfo(motion));
            opt->AddEdge(e);
        }

        if (options_.with_height_) {
            const double info_h = 1.0 / (options_.height_noise_ * options_.height_noise_);
            for (size_t i = 0; i < all_keyframes_.size(); ++i) {
                auto e = std::make_shared<miao::EdgeHeightPrior>();
                e->SetVertex(0, verts[i]);
                e->SetMeasurement(0.0);
                e->SetInformation(Mat1d::Identity() * info_h);
                opt->AddEdge(e);
            }
        }

        active_loop_edges.clear();
        for (size_t i = 0; i < loop_records_.size(); ++i) {
            const auto& rec = loop_records_[i];
            if (!rec.active || rec.permanently_rejected) continue;
            if (rec.idx1 >= verts.size() || rec.idx2 >= verts.size() || rec.idx1 == rec.idx2) continue;

            auto e = std::make_shared<miao::EdgeSE3>();
            e->SetVertex(0, verts[rec.idx1]);
            e->SetVertex(1, verts[rec.idx2]);
            e->SetMeasurement(rec.Tij);
            e->SetInformation(ComputeLoopInfo(rec));

            auto rk = std::make_shared<miao::RobustKernelHuber>();
            rk->SetDelta(huber_delta);
            e->SetRobustKernel(rk);

            opt->AddEdge(e);
            active_loop_edges.emplace_back(i, e);
        }

        opt->InitializeOptimization(0);
        opt->SetVerbose(false);
        const int ran = opt->Optimize(iters);
        return ran >= 0;
    };

    std::vector<SE3> backup;
    backup.reserve(all_keyframes_.size());
    for (const auto& kf : all_keyframes_) backup.push_back(kf->GetOptPose());

    std::vector<std::pair<size_t, std::shared_ptr<miao::EdgeSE3>>> active_edges;
    std::vector<std::shared_ptr<miao::VertexSE3>> verts;

    // Stage 1: wide Huber delta pulls large-drift loops cleanly into the quadratic basin.
    if (!run_solve(std::max(5.0, options_.rk_loop_th_), max_iters, active_edges, verts)) {
        return false;
    }

    // Physical residual check on active loops after convergence.
    bool rejected_any = false;
    if (allow_rejection) {
        for (const auto& kv : active_edges) {
            const auto& rec = loop_records_[kv.first];
            const SE3& T1 = verts[rec.idx1]->Estimate();
            const SE3& T2 = verts[rec.idx2]->Estimate();
            const SE3 err = rec.Tij.inverse() * (T1.inverse() * T2);
            const double dt = err.translation().norm();
            const double drot_deg = err.so3().log().norm() * 180.0 / M_PI;
            if (!std::isfinite(dt) || !std::isfinite(drot_deg) || dt > 1.5 || drot_deg > 8.0) {
                LOG(WARNING) << "Rejecting inconsistent loop " << rec.idx1 << " -> " << rec.idx2 << " (dt=" << dt
                             << "m, drot=" << drot_deg << "deg)";
                loop_records_[kv.first].permanently_rejected = true;
                loop_records_[kv.first].active = false;
                rejected_any = true;
            }
        }
    }

    if (rejected_any) {
        for (size_t i = 0; i < all_keyframes_.size(); ++i) all_keyframes_[i]->SetOptPose(backup[i]);
        const auto reselected = SelectConsistentLoops();
        for (size_t i = 0; i < loop_records_.size(); ++i) loop_records_[i].active = reselected[i];
        if (!run_solve(options_.rk_loop_th_, max_iters, active_edges, verts)) {
            return false;
        }
    } else {
        // Apply Stage-1 estimate and polish with standard Huber delta (always keep Huber active).
        for (size_t i = 0; i < verts.size(); ++i) {
            all_keyframes_[i]->SetOptPose(verts[i]->Estimate());
        }
        run_solve(options_.rk_loop_th_, std::max(40, max_iters / 2), active_edges, verts);
    }

    for (size_t i = 0; i < verts.size(); ++i) {
        all_keyframes_[i]->SetOptPose(verts[i]->Estimate());
    }

    int active_cnt = 0;
    for (const auto& rec : loop_records_) {
        if (rec.active && !rec.permanently_rejected) ++active_cnt;
    }
    const int outliers = static_cast<int>(loop_records_.size()) - active_cnt;
    if (options_.verbose_) {
        LOG(INFO) << "loop outliers: " << outliers << "/" << loop_records_.size();
    }
    return true;
}

void LoopClosing::PoseOptimization() {
    bool added_new_loop = false;
    for (const auto& c : candidates_) {
        if (!c.valid_ || c.idx1_ == c.idx2_) continue;
        const auto pair_key = std::make_pair(std::min(c.idx1_, c.idx2_), std::max(c.idx1_, c.idx2_));
        if (seen_loop_pairs_.count(pair_key)) continue;
        // Never add a loop edge between adjacent keyframes (already connected by odometry).
        if (pair_key.second - pair_key.first <= 1) continue;

        seen_loop_pairs_.insert(pair_key);
        LoopRecord rec;
        rec.idx1 = c.idx1_;
        rec.idx2 = c.idx2_;
        rec.Tij = c.Tij_;
        rec.overlap = c.overlap_;
        rec.inlier_rms = c.inlier_rms_ > 1e-4 ? c.inlier_rms_ : 0.15;
        rec.normal_min_eig = c.normal_min_eig_;
        loop_records_.push_back(rec);
        added_new_loop = true;
    }

    if (!added_new_loop && !options_.optimize_on_every_keyframe_) {
        return;
    }
    if (!added_new_loop && loop_records_.empty() && !options_.with_height_) {
        return;
    }

    if (SolvePoseGraph(80, 1e-4, true)) {
        for (const auto& rec : loop_records_) {
            if (rec.active && !rec.permanently_rejected && rec.idx2 == cur_kf_->GetID()) {
                last_loop_kf_ = cur_kf_;
                break;
            }
        }
        if (loop_cb_) {
            loop_cb_();
        }
        LOG(INFO) << "optimize finished, loops: " << loop_records_.size();
    }
}

void LoopClosing::Finalize() {
    WaitUntilIdle();
    // Graph edges change only in HandleKF. Re-solving the same graph on each
    // save can shift poses slightly after convergence and change voxel membership.
    if (finalized_keyframe_count_ == all_keyframes_.size() || (loop_records_.empty() && !options_.with_height_)) {
        return;
    }
    if (SolvePoseGraph(150, 1e-6, true)) {
        finalized_keyframe_count_ = all_keyframes_.size();
        if (loop_cb_) {
            loop_cb_();
        }
        LOG(INFO) << "finalize pose graph finished, loops: " << loop_records_.size();
    }
}

}  // namespace lightning
