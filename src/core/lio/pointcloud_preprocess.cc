#include <array>
#include "pointcloud_preprocess.h"
#include <cmath>
#include <execution>
#include <limits>

#include <glog/logging.h>

namespace lightning {

void PointCloudPreprocess::Set(LidarType lid_type, double bld, int pfilt_num) {
    lidar_type_ = lid_type;
    blind_ = bld;
    point_filter_num_ = pfilt_num;
}

void PointCloudPreprocess::Process(const sensor_msgs::msg::PointCloud2 ::SharedPtr &msg, PointCloudType::Ptr &pcl_out) {
    switch (lidar_type_) {
        case LidarType::ROBOSENSE:
            RoboSenseHandler(msg);
            break;

        case LidarType::VELO32:
            VelodyneHandler(msg);
            break;

        default:
            LOG(ERROR) << "Error LiDAR Type";
            break;
    }
    *pcl_out = cloud_out_;
}

void PointCloudPreprocess::Process(const livox_ros_driver2::msg::CustomMsg::SharedPtr &msg,
                                   PointCloudType::Ptr &pcl_out) {
    cloud_out_.clear();
    const size_t count = std::min<size_t>(msg->point_num, msg->points.size());
    const unsigned stride = static_cast<unsigned>(std::max(1, point_filter_num_));
    std::array<unsigned, 256> firing{};
    std::array<const livox_ros_driver2::msg::CustomPoint*, 256> previous{};
    cloud_out_.reserve(count / stride + firing.size());

    uint32_t last_offset_ns = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& p = msg->points[i];
        if (p.line >= num_scans_) continue;
        // Interleaved emitters can repeat with exactly the global decimation period.
        // Keep the same fraction of firings from each emitter, staggered in time.
        const uint64_t ordinal = firing[p.line]++;
        const bool retain = (ordinal + p.line) % stride == 0;
        if ((p.tag & 0x30) != 0 && (p.tag & 0x30) != 0x10) continue;
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        last_offset_ns = std::max(last_offset_ns, p.offset_time);
        const double r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        if (!retain || r2 <= blind_ * blind_) continue;
        const auto* last = previous[p.line];
        if (last && std::abs(p.x - last->x) <= 1e-7 && std::abs(p.y - last->y) <= 1e-7 &&
            std::abs(p.z - last->z) <= 1e-7) continue;
        previous[p.line] = &p;

        PointType point{};
        point.x = p.x;
        point.y = p.y;
        point.z = p.z;
        point.intensity = p.reflectivity;
        point.timestamp = p.offset_time * 1e-6;
        cloud_out_.points.push_back(point);
    }

    const double head_time = msg->header.stamp.sec + msg->header.stamp.nanosec / 1e9;
    scan_begin_time_ = head_time;
    scan_end_time_ = head_time + last_offset_ns * 1e-9;

    cloud_out_.width = cloud_out_.size();
    cloud_out_.height = 1;
    cloud_out_.is_dense = false;
    *pcl_out = cloud_out_;
}

void PointCloudPreprocess::RoboSenseHandler(const sensor_msgs::msg::PointCloud2::SharedPtr &msg) {
    cloud_out_.clear();
    cloud_full_.clear();

    pcl::PointCloud<PointType> pl_orig;
    pcl::fromROSMsg(*msg, pl_orig);
    int plsize = pl_orig.size();
    cloud_out_.reserve(plsize);

    const double head_time = msg->header.stamp.sec + msg->header.stamp.nanosec / 1e9;
    double t_min = std::numeric_limits<double>::infinity();
    double t_max = -std::numeric_limits<double>::infinity();
    bool has_point_timestamps = false;

    for (int i = 0; i < plsize; ++i) {
        const auto &pt = pl_orig.points[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z) || !std::isfinite(pt.timestamp)) {
            continue;
        }
        // Guard against zero/corrupt per-point stamps while allowing realistic driver header skew.
        if (pt.timestamp > 1.0 && std::fabs(pt.timestamp - head_time) < 2.0) {
            if (pt.timestamp < t_min) t_min = pt.timestamp;
            if (pt.timestamp > t_max) t_max = pt.timestamp;
            has_point_timestamps = true;
        }
    }

    const bool use_point_bounds = has_point_timestamps && (t_max >= t_min) && ((t_max - t_min) < 1.0);
    scan_begin_time_ = use_point_bounds ? t_min : head_time;
    scan_end_time_ = use_point_bounds ? t_max : head_time;

    for (int i = 0; i < plsize; i++) {
        if (i % point_filter_num_ != 0) {
            continue;
        }

        const auto &pt = pl_orig.points[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
            continue;
        }

        double range = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;

        if (range < (blind_ * blind_)) {
            continue;
        }

        PointType added_pt;
        added_pt.x = pt.x;
        added_pt.y = pt.y;
        added_pt.z = pt.z;
        added_pt.intensity = pt.intensity;

        if (use_point_bounds) {
            if (!std::isfinite(pt.timestamp) || pt.timestamp < t_min || pt.timestamp > t_max) {
                continue;
            }
            added_pt.timestamp = (pt.timestamp - scan_begin_time_) * 1e3;  // ms, >= 0
        } else {
            added_pt.timestamp = 0.0;
        }

        cloud_out_.points.push_back(added_pt);
    }

    cloud_out_.width = cloud_out_.size();
    cloud_out_.height = 1;
    cloud_out_.is_dense = false;
}

void PointCloudPreprocess::VelodyneHandler(const sensor_msgs::msg::PointCloud2::SharedPtr &msg) {
    cloud_out_.clear();
    cloud_full_.clear();

    pcl::PointCloud<velodyne_ros::Point> pl_orig;
    pcl::fromROSMsg(*msg, pl_orig);
    int plsize = pl_orig.points.size();
    cloud_out_.reserve(plsize);

    /*** These variables only works when no point timestamps given ***/
    double omega_l = 3.61;  // scan angular velocity
    std::vector<bool> is_first(num_scans_, true);
    std::vector<double> yaw_fp(num_scans_, 0.0);    // yaw of first scan point
    std::vector<float> yaw_last(num_scans_, 0.0);   // yaw of last scan point
    std::vector<float> time_last(num_scans_, 0.0);  // last offset time
    /*****************************************************************/

    if (pl_orig.points[plsize - 1].time > 0) {
        given_offset_time_ = true;
    } else {
        given_offset_time_ = false;
        double yaw_first = atan2(pl_orig.points[0].y, pl_orig.points[0].x) * 57.29578;
        double yaw_end = yaw_first;
        int layer_first = pl_orig.points[0].ring;
        for (uint i = plsize - 1; i > 0; i--) {
            if (pl_orig.points[i].ring == layer_first) {
                yaw_end = atan2(pl_orig.points[i].y, pl_orig.points[i].x) * 57.29578;
                break;
            }
        }
    }

    for (int i = 0; i < plsize; i++) {
        PointType added_pt;

        added_pt.x = pl_orig.points[i].x;
        added_pt.y = pl_orig.points[i].y;
        added_pt.z = pl_orig.points[i].z;
        added_pt.intensity = pl_orig.points[i].intensity;
        added_pt.timestamp = pl_orig.points[i].time * time_scale_;  // curvature unit: ms

        if (!given_offset_time_) {
            int layer = pl_orig.points[i].ring;
            double yaw_angle = atan2(added_pt.y, added_pt.x) * 57.2957;

            if (is_first[layer]) {
                yaw_fp[layer] = yaw_angle;
                is_first[layer] = false;
                added_pt.timestamp = 0.0;
                yaw_last[layer] = yaw_angle;
                time_last[layer] = added_pt.timestamp;
                continue;
            }

            // compute offset time
            if (yaw_angle <= yaw_fp[layer]) {
                added_pt.timestamp = (yaw_fp[layer] - yaw_angle) / omega_l;
            } else {
                added_pt.timestamp = (yaw_fp[layer] - yaw_angle + 360.0) / omega_l;
            }

            if (added_pt.timestamp < time_last[layer]) {
                added_pt.timestamp += 360.0 / omega_l;
            }

            yaw_last[layer] = yaw_angle;
            time_last[layer] = added_pt.timestamp;
        }

        if (i % point_filter_num_ == 0) {
            if (added_pt.x * added_pt.x + added_pt.y * added_pt.y + added_pt.z * added_pt.z > (blind_ * blind_)) {
                cloud_out_.points.push_back(added_pt);
            }
        }
    }

    double max_offset_ms = 0.0;
    for (const auto &pt : cloud_out_.points) {
        if (pt.timestamp > max_offset_ms) {
            max_offset_ms = pt.timestamp;
        }
    }
    const double head_time = msg->header.stamp.sec + msg->header.stamp.nanosec / 1e9;
    scan_begin_time_ = head_time;
    scan_end_time_ = head_time + max_offset_ms / 1e3;

    cloud_out_.width = cloud_out_.size();
    cloud_out_.height = 1;
    cloud_out_.is_dense = false;
}

}  // namespace lightning
