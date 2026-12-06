#pragma once

#ifndef FASTER_LIO_IMU_PROCESSING_H
#define FASTER_LIO_IMU_PROCESSING_H

#include <glog/logging.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <vector>

#include "common/eigen_types.h"
#include "common/measure_group.h"
#include "common/point_def.h"
#include "core/lio/eskf.hpp"
#include "core/lio/imu_filter.h"
#include "core/lio/pose6d.h"
#include "utils/timer.h"

namespace lightning {

/// IMU处理类
class ImuProcess {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    ImuProcess();
    ~ImuProcess();

    void Reset();
    void SetExtrinsic(const Vec3d &transl, const Mat3d &rot);
    void SetGyrCov(const Vec3d &scaler);
    void SetAccCov(const Vec3d &scaler);
    void SetGyrBiasCov(const Vec3d &b_g);
    void SetAccBiasCov(const Vec3d &b_a);

    void Process(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &scan);

    bool IsIMUInited() const { return imu_need_init_ == false; }
    void SetUseIMUFilter(bool enabled) { use_imu_filter_ = enabled; }
    bool UseIMUFilter() const { return use_imu_filter_; }

    double GetMeanAccNorm() const { return mean_acc_.norm(); }

    Eigen::Matrix<double, 12, 12> Q_;
    Vec3d cov_acc_;
    Vec3d cov_gyr_;
    Vec3d cov_acc_scale_;
    Vec3d cov_gyr_scale_;
    Vec3d cov_bias_gyr_;
    Vec3d cov_bias_acc_;

   private:
    void IMUInit(const MeasureGroup &meas, ESKF &kf_state, int &N);
    void UndistortPcl(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &pcl_out);

    static inline constexpr int max_init_count_ = 20;

    PointCloudType::Ptr cur_pcl_un_ = nullptr;
    lightning::IMUPtr last_imu_ = nullptr;
    std::deque<lightning::IMUPtr> imu_queue_;

    std::deque<Pose6D> imu_pose_history_;
    double last_prop_time_ = 0.0;
    Mat3d R_lidar_imu_ = Mat3d ::Identity();
    Vec3d t_lidar_mu_ = Vec3d ::Zero();
    Vec3d mean_acc_ = Vec3d::Zero();
    Vec3d mean_gyr_ = Vec3d::Zero();
    Vec3d angvel_last_ = Vec3d ::Zero();
    Vec3d acc_s_last_ = Vec3d ::Zero();

    double last_lidar_end_time_ = 0;
    int init_iter_num_ = 1;
    bool b_first_frame_ = true;
    bool imu_need_init_ = true;

    bool use_imu_filter_ = true;
    IMUFilter filter_;
};

inline ImuProcess::ImuProcess() : b_first_frame_(true), imu_need_init_(true) {
    init_iter_num_ = 1;
    Q_.setZero();
    Q_.diagonal() << 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5;
    cov_acc_ = Vec3d(0.1, 0.1, 0.1);
    cov_gyr_ = Vec3d(0.1, 0.1, 0.1);
    cov_bias_gyr_ = Vec3d(0.0001, 0.0001, 0.0001);
    cov_bias_acc_ = Vec3d(0.0001, 0.0001, 0.0001);
    mean_acc_ = Vec3d(0, 0, -1.0);
    mean_gyr_ = Vec3d(0, 0, 0);
    last_imu_.reset(new lightning::IMU());
}

inline ImuProcess::~ImuProcess() {}

inline void ImuProcess::Reset() {
    mean_acc_ = Vec3d(0, 0, -1.0);
    mean_gyr_ = Vec3d(0, 0, 0);
    angvel_last_.setZero();

    imu_need_init_ = true;
    init_iter_num_ = 1;
    imu_queue_.clear();
    imu_pose_history_.clear();
    last_prop_time_ = 0.0;
    last_imu_.reset(new lightning::IMU());
    cur_pcl_un_.reset(new PointCloudType());
}

inline void ImuProcess::SetExtrinsic(const Vec3d &transl, const Mat3d &rot) {
    t_lidar_mu_ = transl;
    R_lidar_imu_ = rot;
}

inline void ImuProcess::SetGyrCov(const Vec3d &scaler) { cov_gyr_scale_ = scaler; }

inline void ImuProcess::SetAccCov(const Vec3d &scaler) { cov_acc_scale_ = scaler; }

inline void ImuProcess::SetGyrBiasCov(const Vec3d &b_g) { cov_bias_gyr_ = b_g; }

inline void ImuProcess::SetAccBiasCov(const Vec3d &b_a) { cov_bias_acc_ = b_a; }

inline void ImuProcess::IMUInit(const MeasureGroup &meas, ESKF &kf_state, int &N) {
    /** 1. initializing the gravity_, gyro bias, acc and gyro covariance
     ** 2. normalize the acceleration measurenments to unit gravity_ **/

    Vec3d cur_acc, cur_gyr;

    if (b_first_frame_) {
        Reset();
        N = 1;
        b_first_frame_ = false;
        const auto &imu_acc = meas.imu_.front()->linear_acceleration;
        const auto &gyr_acc = meas.imu_.front()->angular_velocity;
        mean_acc_ = imu_acc;
        mean_gyr_ = gyr_acc;
    }

    for (const auto &imu : meas.imu_) {
        const auto &imu_acc = imu->linear_acceleration;
        const auto &gyr_acc = imu->angular_velocity;
        cur_acc = imu_acc;
        cur_gyr = gyr_acc;

        mean_acc_ += (cur_acc - mean_acc_) / N;
        mean_gyr_ += (cur_gyr - mean_gyr_) / N;

        cov_acc_ =
            cov_acc_ * (N - 1.0) / N + (cur_acc - mean_acc_).cwiseProduct(cur_acc - mean_acc_) * (N - 1.0) / (N * N);
        cov_gyr_ =
            cov_gyr_ * (N - 1.0) / N + (cur_gyr - mean_gyr_).cwiseProduct(cur_gyr - mean_gyr_) * (N - 1.0) / (N * N);

        N++;
    }

    auto init_state = kf_state.GetX();
    init_state.timestamp_ = meas.imu_.back()->timestamp;
    init_state.grav_ = S2(-mean_acc_ / mean_acc_.norm() * G_m_s2);
    init_state.bg_ = mean_gyr_;
    init_state.offset_t_lidar_ = t_lidar_mu_;
    init_state.offset_R_lidar_ = R_lidar_imu_;
    kf_state.ChangeX(init_state);

    auto init_P = kf_state.GetP();
    init_P.setIdentity();
    init_P(6, 6) = init_P(7, 7) = init_P(8, 8) = 0.00001;
    init_P(9, 9) = init_P(10, 10) = init_P(11, 11) = 0.00001;
    init_P(15, 15) = init_P(16, 16) = init_P(17, 17) = 0.0001;
    init_P(18, 18) = init_P(19, 19) = init_P(20, 20) = 0.001;
    init_P(21, 21) = init_P(22, 22) = 0.00001;
    kf_state.ChangeP(init_P);

    last_imu_ = meas.imu_.back();
}

inline void ImuProcess::UndistortPcl(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &pcl_out) {
    /*** add the imu_ of the last frame-tail to the front of current frame-head ***/
    auto v_imu = meas.imu_;
    if (use_imu_filter_) {
        for (auto &imu : v_imu) {
            auto imu_f = filter_.Filter(*imu);
            *imu = imu_f;
        }
    }
    v_imu.push_front(last_imu_);
    const double &imu_end_time = v_imu.back()->timestamp;

    const double &pcl_beg_time = meas.lidar_begin_time_;
    const double &pcl_end_time = meas.lidar_end_time_;

    /*** Anchor rolling deskew history continuously to the latest post-update state ***/
    auto imu_state = kf_state.GetX();
    const double anchor_time = last_lidar_end_time_ > 0.0 ? last_lidar_end_time_ : last_imu_->timestamp;
    if (!imu_pose_history_.empty()) {
        // Align recent prior-scan history with the post-update state so overlapping scans
        // whose earliest points precede last_lidar_end_time_ deskew without a seam jump.
        const Pose6D prev_end = imu_pose_history_.back();
        const Mat3d R_corr = imu_state.rot_.matrix() * prev_end.rot.transpose();
        for (auto &p : imu_pose_history_) {
            p.rot = R_corr * p.rot;
            p.pos = imu_state.pos_ + R_corr * (p.pos - prev_end.pos);
            p.vel = R_corr * p.vel;
            p.acc = R_corr * p.acc;
        }
        if (std::fabs(imu_pose_history_.back().offset_time - anchor_time) < 1e-6) {
            imu_pose_history_.back() =
                Pose6D(anchor_time, acc_s_last_, angvel_last_, imu_state.vel_, imu_state.pos_, imu_state.rot_.matrix());
        } else {
            imu_pose_history_.emplace_back(anchor_time, acc_s_last_, angvel_last_, imu_state.vel_, imu_state.pos_,
                                           imu_state.rot_.matrix());
        }
    } else {
        imu_pose_history_.emplace_back(anchor_time, acc_s_last_, angvel_last_, imu_state.vel_, imu_state.pos_,
                                       imu_state.rot_.matrix());
    }

    auto predict_substepped = [&](double total_dt, const Vec3d &gyro_in, const Vec3d &acc_in) {
        if (total_dt <= 1e-9) return;
        const int steps = total_dt > 0.025 ? static_cast<int>(std::ceil(total_dt / 0.01)) : 1;
        const double sub_dt = total_dt / steps;

        // Physical impact/saturation guard: hard mechanical shocks (> 3g) induce MEMS cross-axis
        // nonlinearity and aliasing; cap extreme acceleration impulses and inflate Q_acc accordingly.
        Vec3d acc_use = acc_in;
        const double acc_norm = acc_in.norm();
        double acc_cov_scale = 1.0;
        if (acc_norm > 22.0) {
            const double excess = (acc_norm - 22.0) / 5.0;
            acc_cov_scale = 1.0 + excess * excess;
            if (acc_norm > 30.0) {
                acc_use *= (30.0 / acc_norm);
            }
        }

        Q_.block<3, 3>(0, 0).diagonal() = cov_gyr_;
        Q_.block<3, 3>(3, 3).diagonal() = cov_acc_ * acc_cov_scale;
        Q_.block<3, 3>(6, 6).diagonal() = cov_bias_gyr_;
        Q_.block<3, 3>(9, 9).diagonal() = cov_bias_acc_;
        for (int s = 0; s < steps; ++s) {
            kf_state.Predict(sub_dt, Q_, gyro_in, acc_use);
        }
    };

    /*** forward propagation at each imu_ point ***/
    Vec3d angvel_avr, acc_avr, acc_imu, vel_imu, pos_imu;
    Mat3d R_imu;

    double dt = 0;
    Vec3d acc = Vec3d::Zero();
    Vec3d gyro = Vec3d::Zero();
    bool has_valid_imu_step = false;

    for (auto it_imu = v_imu.begin(); it_imu < (v_imu.end() - 1); it_imu++) {
        auto &&head = *(it_imu);
        auto &&tail = *(it_imu + 1);

        if (tail->timestamp <= last_lidar_end_time_) {
            continue;
        }

        angvel_avr = .5 * (head->angular_velocity + tail->angular_velocity);
        acc_avr = .5 * (head->linear_acceleration + tail->linear_acceleration);

        acc_avr = acc_avr * G_m_s2 / mean_acc_.norm();

        if (head->timestamp < last_lidar_end_time_) {
            dt = tail->timestamp - last_lidar_end_time_;
        } else {
            dt = tail->timestamp - head->timestamp;
        }

        acc = acc_avr;
        gyro = angvel_avr;

        if (dt <= 0.0) {
            continue;
        }
        if (dt > 0.5) {
            LOG(ERROR) << "get abnormal dt: " << dt;
            kf_state.SetTime((*it_imu)->timestamp);
            break;
        }

        predict_substepped(dt, gyro, acc);
        has_valid_imu_step = true;

        /* save the poses at each IMU measurement using absolute timestamps */
        imu_state = kf_state.GetX();
        angvel_last_ = angvel_avr - imu_state.bg_;
        acc_s_last_ = imu_state.rot_ * (acc_avr - imu_state.ba_);
        for (int i = 0; i < 3; i++) {
            acc_s_last_[i] += imu_state.grav_[i];
        }
        if (kf_state.ConstantVelocity()) {
            // Deskew with the same translational model used by prediction.
            acc_s_last_.setZero();
        }

        if (imu_pose_history_.empty() || tail->timestamp > imu_pose_history_.back().offset_time) {
            imu_pose_history_.emplace_back(
                Pose6D(tail->timestamp, acc_s_last_, angvel_last_, imu_state.vel_, imu_state.pos_,
                       imu_state.rot_.matrix()));
        }
    }

    /*** calculated the pos and attitude prediction at the frame-end ***/
    const double prop_from = has_valid_imu_step ? imu_end_time : anchor_time;
    const double tail_dt = pcl_end_time - prop_from;
    if (tail_dt > 1e-9 && tail_dt <= 0.5) {
        if (!has_valid_imu_step) {
            gyro = v_imu.back()->angular_velocity;
            acc = v_imu.back()->linear_acceleration * G_m_s2 / mean_acc_.norm();
        }
        predict_substepped(tail_dt, gyro, acc);
        imu_state = kf_state.GetX();
        angvel_last_ = gyro - imu_state.bg_;
        acc_s_last_ = imu_state.rot_ * (acc - imu_state.ba_);
        for (int i = 0; i < 3; i++) {
            acc_s_last_[i] += imu_state.grav_[i];
        }
        if (kf_state.ConstantVelocity()) {
            acc_s_last_.setZero();
        }
        imu_pose_history_.emplace_back(
            Pose6D(pcl_end_time, acc_s_last_, angvel_last_, imu_state.vel_, imu_state.pos_, imu_state.rot_.matrix()));
    } else {
        imu_state = kf_state.GetX();
    }

    last_imu_ = meas.imu_.back();
    last_lidar_end_time_ = pcl_end_time;

    // Keep at most ~0.6 s of rolling pose history before current scan begin.
    while (imu_pose_history_.size() > 2 && imu_pose_history_[1].offset_time < pcl_beg_time - 0.6) {
        imu_pose_history_.pop_front();
    }

    /*** sort point clouds by offset time ***/
    pcl_out = meas.scan_;
    std::sort(pcl_out->points.begin(), pcl_out->points.end(),
              [](const PointType &p1, const PointType &p2) { return p1.timestamp < p2.timestamp; });

    /*** undistort each lidar point (backward propagation using absolute point times) ***/
    if (pcl_out->empty() || imu_pose_history_.size() < 2) {
        return;
    }

    auto it_pcl = pcl_out->points.end() - 1;
    for (auto it_kp = imu_pose_history_.end() - 1; it_kp != imu_pose_history_.begin(); it_kp--) {
        auto head = it_kp - 1;
        auto tail = it_kp;
        R_imu = (head->rot);
        vel_imu = (head->vel);
        pos_imu = (head->pos);
        acc_imu = (tail->acc);
        angvel_avr = (tail->gyr);

        for (; pcl_beg_time + it_pcl->timestamp / double(1000) > head->offset_time; it_pcl--) {
            dt = (pcl_beg_time + it_pcl->timestamp / double(1000)) - head->offset_time;

            Mat3d R_i(R_imu * SO3::exp(angvel_avr * dt).matrix());

            Vec3d P_i(it_pcl->x, it_pcl->y, it_pcl->z);
            Vec3d T_ei(pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt - imu_state.pos_);
            Vec3d p_compensate = imu_state.offset_R_lidar_.inverse() *
                                 (imu_state.rot_.inverse() *
                                      (R_i * (imu_state.offset_R_lidar_ * P_i + imu_state.offset_t_lidar_) + T_ei) -
                                  imu_state.offset_t_lidar_);

            it_pcl->x = p_compensate(0);
            it_pcl->y = p_compensate(1);
            it_pcl->z = p_compensate(2);

            if (it_pcl == pcl_out->points.begin()) {
                return;
            }
        }
    }
}

inline void ImuProcess::Process(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &scan) {
    if (meas.imu_.empty()) {
        return;
    }

    if (imu_need_init_) {
        /// The very first lidar frame
        IMUInit(meas, kf_state, init_iter_num_);

        imu_need_init_ = true;

        last_imu_ = meas.imu_.back();

        auto imu_state = kf_state.GetX();
        if (init_iter_num_ > max_init_count_) {
            cov_acc_ *= pow(G_m_s2 / mean_acc_.norm(), 2);
            imu_need_init_ = false;

            cov_acc_ = cov_acc_scale_;
            cov_gyr_ = cov_gyr_scale_;
            LOG(INFO) << "imu init done, bg: " << imu_state.bg_.transpose() << ", ba: " << imu_state.ba_.transpose();
        } else {
            LOG(INFO) << "waiting for imu init ... " << init_iter_num_;
        }

        return;
    }

    Timer::Evaluate([&, this]() { UndistortPcl(meas, kf_state, scan); }, "Undistort Pcl");
}
}  // namespace lightning

#endif
