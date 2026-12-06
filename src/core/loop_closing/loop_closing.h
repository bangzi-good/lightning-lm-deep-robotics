//
// Created by xiang on 25-4-21.
//

#ifndef LIGHTNING_LOOP_CLOSING_H
#define LIGHTNING_LOOP_CLOSING_H

#include <set>
#include <utility>
#include <vector>

#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "utils/async_message_process.h"

#include "core/graph/optimizer.h"
#include "core/types/edge_se3.h"

namespace lightning {

/**
 * General 3D revisit loop closing and pose-graph optimization.
 */
class LoopClosing {
   public:
    struct Options {
        Options() {}

        bool verbose_ = true;       // 输出调试信息
        bool online_mode_ = false;  // 切换离线-在线模式

        int loop_kf_gap_ = 4;        // Cooldown after an accepted loop closure
        int loop_retry_kf_gap_ = 2;  // Cooldown after an unsuccessful attempt
        int min_id_interval_ = 15;   // Minimum separation between candidate passes
        int closest_id_th_ = 25;     // Minimum keyframe ID separation from current KF
        double min_loop_arc_ = 25.0; // Minimum trajectory arc length separation (m)
        double max_range_ = 60.0;    // Maximum 2D search radius (m)
        double ndt_score_th_ = 0.6;  // Legacy NDT threshold (kept for YAML compatibility)

        int submap_half_size_ = 5;   // Target submap half-window in keyframes
        int query_submap_size_ = 5;  // Causal query submap size in keyframes
        int max_candidates_per_kf_ = 4;
        bool verify_revisits_ = true;  // General 3D coarse-to-fine ICP + invariant verification

        /// Pose-graph weights
        double motion_trans_noise_ = 0.1;               // Base odometry translation sigma (m)
        double motion_rot_noise_ = 3.0 * M_PI / 180.0;  // Legacy fallback rotation sigma (rad)

        double loop_trans_noise_ = 0.08;                // Base loop translation sigma (m)
        double loop_rot_noise_ = 0.5 * M_PI / 180.0;    // Base loop rotation sigma (rad)

        double rk_loop_th_ = 3.0;  // Huber robust kernel delta (in sigma units)

        bool with_height_ = false;
        bool optimize_on_every_keyframe_ = false;
        double height_noise_ = 0.1;
    };

    LoopClosing(Options options = Options()) { options_ = options; }
    ~LoopClosing();

    void Init(const std::string yaml_path);

    /// 向回环中添加一个关键帧
    void AddKF(Keyframe::Ptr kf);
    void WaitUntilIdle() { kf_thread_.WaitUntilIdle(); }

    /// Run a final deterministic full-graph convergence pass before map export.
    void Finalize();

    /// 如果检测到新地回环并发生了优化，则调用回调
    using LoopClosedCallback = std::function<void()>;
    void SetLoopClosedCB(LoopClosedCallback cb) { loop_cb_ = cb; }

   protected:
    struct LoopRecord {
        uint64_t idx1 = 0;
        uint64_t idx2 = 0;
        SE3 Tij;
        double overlap = 0.0;
        double inlier_rms = 0.15;
        double normal_min_eig = 0.1;
        bool permanently_rejected = false;
        bool active = true;
    };

    void HandleKF(Keyframe::Ptr kf);
    void DetectLoopCandidates();
    void ComputeLoopCandidates();
    void ComputeForCandidate(LoopCandidate& c);
    void ComputeForCandidateLegacyNDT(LoopCandidate& c);
    void PoseOptimization();

    std::vector<bool> SelectConsistentLoops() const;
    Mat6d ComputeOdomInfo(const SE3& rel_motion) const;
    Mat6d ComputeLoopInfo(const LoopRecord& rec) const;
    bool SolvePoseGraph(int max_iters, double eps_chi2, bool allow_rejection);

    Options options_;

    Keyframe::Ptr last_kf_ = nullptr;
    Keyframe::Ptr last_loop_kf_ = nullptr;
    Keyframe::Ptr last_attempt_kf_ = nullptr;
    Keyframe::Ptr cur_kf_ = nullptr;
    std::vector<Keyframe::Ptr> all_keyframes_;
    size_t finalized_keyframe_count_ = 0;
    std::vector<double> kf_path_len_;
    std::vector<LoopCandidate> candidates_;
    std::vector<LoopRecord> loop_records_;
    std::set<std::pair<uint64_t, uint64_t>> seen_loop_pairs_;

    AsyncMessageProcess<Keyframe::Ptr> kf_thread_;

    Mat6d info_motion_ = Mat6d::Identity();
    Mat6d info_loops_ = Mat6d::Identity();

    LoopClosedCallback loop_cb_;
};

}  // namespace lightning

#endif  // LIGHTNING_LOOP_CLOSING_H
