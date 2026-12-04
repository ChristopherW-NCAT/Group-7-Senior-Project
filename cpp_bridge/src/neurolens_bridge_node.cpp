#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef USE_ROS2
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/string.hpp"
#endif

// Single object detection from motion_tracker.py
struct Detection {
    std::string label;
    int origin_x = 0;
    int origin_y = 0;
    int width = 0;
    int height = 0;
    double confidence = 0.0;
    double metric_depth_m = -1.0;
};

// Summary of a 32FC1 metric depth image projected into 3D world height (Z)
struct DepthScanResult {
    bool valid = false;
    double left_min_m = 99.0;
    double center_min_m = 99.0;
    double right_min_m = 99.0;
    double overhead_min_m = 99.0;
    bool curb_drop_left = false;
    bool curb_drop_right = false;
    double curb_left_dist_m = 99.0;
    double curb_right_dist_m = 99.0;
};

// 4-channel haptic vest PWM outputs (0-100%) and fused hazard decision
struct HapticCommand {
    int front_left = 0;
    int front_right = 0;
    int lower_left = 0;
    int lower_right = 0;
    int pulse_hz = 0;       // 0 = off, 2 = warning, 5 = caution, -1 = continuous
    int lower_mode = 0;     // 0 = off, 1 = low hum (35%), 2 = caution pulse (70%), 3 = immediate (100%)
    double distance_m = 99.0;
    int primary_x = -1;
    int primary_y = -1;
    int primary_w = 0;
    int primary_h = 0;
    std::string primary_label = "none";
    std::string hazard_type = "CLEAR";
    std::string zone_name = "Clear";
    std::string proximity = "NONE";
    std::string navigation_hint = "Path clear";
};

class NeuroLensBridge {
public:
    // Defaults match simulation/worlds/demo_world.sdf (640x640, Z=1.4m, pitch=20 deg, FOV=70 deg)
    NeuroLensBridge(int frame_width = 640,
                    int frame_height = 640,
                    double min_confidence = 45.0,
                    int speech_cooldown_sec = 4,
                    double camera_height_m = 1.40,
                    double camera_pitch_rad = 0.349066,
                    double camera_vfov_rad = 1.2217)
        : frame_width_(frame_width),
          frame_height_(frame_height),
          min_confidence_(min_confidence),
          speech_cooldown_sec_(speech_cooldown_sec),
          camera_height_m_(camera_height_m),
          camera_pitch_rad_(camera_pitch_rad),
          camera_vfov_rad_(camera_vfov_rad) {}

    // Parses "label|x|y|w|h|confidence" or "label|x|y|w|h|confidence|depth_m"
    bool parseSingleDetection(const std::string& raw_msg, Detection& out_detection) const {
        std::stringstream ss(raw_msg);
        std::string token;
        std::vector<std::string> parts;

        while (std::getline(ss, token, '|')) {
            parts.push_back(token);
        }

        if (parts.size() != 6 && parts.size() != 7) {
            return false;
        }

        try {
            out_detection.label = parts[0];
            out_detection.origin_x = std::stoi(parts[1]);
            out_detection.origin_y = std::stoi(parts[2]);
            out_detection.width = std::stoi(parts[3]);
            out_detection.height = std::stoi(parts[4]);
            out_detection.confidence = std::stod(parts[5]);
            out_detection.metric_depth_m = (parts.size() == 7) ? std::stod(parts[6]) : -1.0;
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    // Parses a semicolon-delimited batch of detections from a single frame
    std::vector<Detection> parseDetectionBatch(const std::string& raw_batch) const {
        std::vector<Detection> results;
        std::stringstream ss(raw_batch);
        std::string item;

        while (std::getline(ss, item, ';')) {
            if (item.empty()) {
                continue;
            }
            Detection det;
            if (parseSingleDetection(item, det) && det.confidence >= min_confidence_) {
                results.push_back(det);
            }
        }
        return results;
    }

    // Maps bounding box center X to Left, Center, or Right zone
    std::string classifyHorizontalZone(const Detection& det) const {
        int obj_center_x = det.origin_x + (det.width / 2);

        if (obj_center_x < frame_width_ / 3) {
            return "Left Zone";
        } else if (obj_center_x < 2 * (frame_width_ / 3)) {
            return "Center Zone";
        }
        return "Right Zone";
    }

    // Estimates distance (meters) using metric depth when present, else bounding-box height
    double estimateDetectionDistance(const Detection& det) const {
        if (det.metric_depth_m >= 0.3 && det.metric_depth_m <= 8.0) {
            return det.metric_depth_m;
        }
        double height_ratio = std::max(0.05, static_cast<double>(det.height) /
                                             static_cast<double>(frame_height_));
        return std::clamp(1.25 / height_ratio, 0.5, 5.0);
    }

    // Samples robust median depth inside a bounding box from a 32FC1 depth frame
    double sampleBoxDepth(const float* depth_data, int width, int height,
                          const Detection& det) const {
        if (!depth_data || width <= 0 || height <= 0) {
            return -1.0;
        }

        int x0 = std::clamp(det.origin_x + det.width / 4, 0, width - 1);
        int x1 = std::clamp(det.origin_x + (3 * det.width) / 4, 0, width - 1);
        int y0 = std::clamp(det.origin_y + det.height / 4, 0, height - 1);
        int y1 = std::clamp(det.origin_y + (3 * det.height) / 4, 0, height - 1);

        std::vector<float> samples;
        for (int y = y0; y <= y1; y += 4) {
            for (int x = x0; x <= x1; x += 4) {
                float d = depth_data[y * width + x];
                if (std::isfinite(d) && d >= 0.3f && d <= 8.0f) {
                    samples.push_back(d);
                }
            }
        }

        if (samples.empty()) {
            return -1.0;
        }
        std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
        return static_cast<double>(samples[samples.size() / 2]);
    }

    // Projects 32FC1 depth pixels into 3D world height (Z) to detect obstacles, overhead hazards, and curb drop-offs
    DepthScanResult analyzeDepthFrame(const float* depth_data, int width, int height) const {
        DepthScanResult scan;
        if (!depth_data || width <= 0 || height <= 0) {
            return scan;
        }
        scan.valid = true;

        const double fy = (static_cast<double>(height) * 0.5) / std::tan(camera_vfov_rad_ * 0.5);
        const double cy = static_cast<double>(height) * 0.5;
        const double sin_p = std::sin(camera_pitch_rad_);
        const double cos_p = std::cos(camera_pitch_rad_);
        const int third = width / 3;
        const int half = width / 2;

        std::vector<double> left_obs, center_obs, right_obs, overhead_obs;
        std::vector<double> curb_left_dists, curb_right_dists;

        for (int y = 0; y < height; y += 4) {
            double y_norm = (static_cast<double>(y) - cy) / fy;
            for (int x = 0; x < width; x += 4) {
                float d = depth_data[y * width + x];
                if (!std::isfinite(d) || d < 0.35f || d > 5.0f) {
                    continue;
                }

                double y_cam = static_cast<double>(d) * y_norm;
                double z_world = camera_height_m_ - (static_cast<double>(d) * sin_p + y_cam * cos_p);
                double x_fwd = static_cast<double>(d) * cos_p - y_cam * sin_p;

                if (x_fwd < 0.4 || x_fwd > 4.2) {
                    continue;
                }

                // 1. Curb / stair drop-off (ground below -10 cm)
                if (z_world <= -0.10 && z_world >= -0.80) {
                    if (x < half) {
                        curb_left_dists.push_back(x_fwd);
                    } else {
                        curb_right_dists.push_back(x_fwd);
                    }
                    continue;
                }

                // 2. Overhead / low-ceiling / low-branch hazard (1.45m to 1.98m head height)
                if (z_world >= 1.45 && z_world <= 1.98 && x_fwd <= 3.2 &&
                    x >= width / 6 && x <= (5 * width) / 6) {
                    overhead_obs.push_back(x_fwd);
                }

                // 3. Path-level physical obstacles (0.15m to 1.55m: cars, trash cans, people, poles, walls)
                if (z_world >= 0.15 && z_world <= 1.55) {
                    if (x < third) {
                        left_obs.push_back(x_fwd);
                    } else if (x < 2 * third) {
                        center_obs.push_back(x_fwd);
                    } else {
                        right_obs.push_back(x_fwd);
                    }
                }
            }
        }

        auto robustNear = [](std::vector<double>& vals, size_t min_pts) -> double {
            if (vals.size() < min_pts) {
                return 99.0;
            }
            size_t idx = std::min(vals.size() - 1, static_cast<size_t>(0.10 * vals.size()));
            std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
            return vals[idx];
        };

        scan.left_min_m = robustNear(left_obs, 12);
        scan.center_min_m = robustNear(center_obs, 12);
        scan.right_min_m = robustNear(right_obs, 12);
        scan.overhead_min_m = robustNear(overhead_obs, 10);

        scan.curb_left_dist_m = robustNear(curb_left_dists, 18);
        scan.curb_right_dist_m = robustNear(curb_right_dists, 18);
        scan.curb_drop_left = (scan.curb_left_dist_m <= 4.0);
        scan.curb_drop_right = (scan.curb_right_dist_m <= 4.0);

        return scan;
    }

    // Selects the single object posing the highest collision risk (closest + Center Zone weighted)
    bool selectHighestRiskDetection(const std::vector<Detection>& detections,
                                    Detection& out_best,
                                    double& out_distance_m) const {
        double best_risk = -1.0;
        bool found = false;

        for (const auto& det : detections) {
            if (det.confidence < min_confidence_) {
                continue;
            }
            double dist = estimateDetectionDistance(det);
            std::string zone = classifyHorizontalZone(det);
            double zone_weight = (zone == "Center Zone") ? 1.45 : 1.0;
            double risk = zone_weight / std::max(0.3, dist);

            if (risk > best_risk) {
                best_risk = risk;
                out_best = det;
                out_distance_m = dist;
                found = true;
            }
        }
        return found;
    }

    // Maps metric distance (0.5m-4.0m) to SRS 3-tier PWM intensity and pulse frequency
    void mapDistanceToPwm(double dist_m, int& out_pwm, int& out_hz,
                          std::string& out_tier) const {
        if (dist_m < 1.2) {
            out_pwm = 100;
            out_hz = -1;
            out_tier = "IMMEDIATE";
        } else if (dist_m <= 2.5) {
            out_pwm = 70;
            out_hz = 5;
            out_tier = "CAUTION";
        } else if (dist_m <= 4.0) {
            out_pwm = 40;
            out_hz = 2;
            out_tier = "WARNING";
        } else {
            out_pwm = 0;
            out_hz = 0;
            out_tier = "NONE";
        }
    }

    // Fuses highest-risk detected object, raw depth obstacles, overhead hazards, and curb drop-offs
    HapticCommand computeFusedHapticCommand(const std::vector<Detection>& detections,
                                            const DepthScanResult& depth_scan) const {
        HapticCommand cmd;

        // 1. Evaluate highest-risk semantic/contour detection from motion_tracker.py
        Detection best_det;
        double best_dist = 99.0;
        bool has_obj = selectHighestRiskDetection(detections, best_det, best_dist);

        if (has_obj && best_dist <= 4.0) {
            int pwm = 0, hz = 0;
            std::string tier;
            mapDistanceToPwm(best_dist, pwm, hz, tier);

            cmd.primary_label = best_det.label;
            cmd.primary_x = best_det.origin_x;
            cmd.primary_y = best_det.origin_y;
            cmd.primary_w = best_det.width;
            cmd.primary_h = best_det.height;
            cmd.zone_name = classifyHorizontalZone(best_det);
            cmd.distance_m = best_dist;
            cmd.proximity = tier;
            cmd.pulse_hz = hz;
            cmd.hazard_type = (best_det.label == "obstacle") ? "DEPTH_OBSTACLE" : "OBJECT";

            if (cmd.zone_name == "Left Zone") {
                cmd.front_left = pwm;
                cmd.navigation_hint = "Veer right";
            } else if (cmd.zone_name == "Center Zone") {
                cmd.front_left = pwm;
                cmd.front_right = pwm;
                cmd.navigation_hint = "Stop or step around";
            } else {
                cmd.front_right = pwm;
                cmd.navigation_hint = "Veer left";
            }
        }

        // 2. Raw 3D depth fallback for any obstacle missed by contour/semantic detection
        if (depth_scan.valid) {
            struct SectorDepth {
                std::string zone;
                double dist;
            };
            std::vector<SectorDepth> sectors = {
                {"Left Zone", depth_scan.left_min_m},
                {"Center Zone", depth_scan.center_min_m},
                {"Right Zone", depth_scan.right_min_m}
            };

            double best_depth_risk = -1.0;
            SectorDepth closest_sector{"Clear", 99.0};
            for (const auto& s : sectors) {
                if (s.dist <= 4.0) {
                    double w = (s.zone == "Center Zone") ? 1.45 : 1.0;
                    double r = w / std::max(0.3, s.dist);
                    if (r > best_depth_risk) {
                        best_depth_risk = r;
                        closest_sector = s;
                    }
                }
            }

            if (closest_sector.dist + 0.15 < cmd.distance_m && closest_sector.dist <= 4.0) {
                int pwm = 0, hz = 0;
                std::string tier;
                mapDistanceToPwm(closest_sector.dist, pwm, hz, tier);

                cmd.primary_label = "obstacle";
                cmd.hazard_type = "DEPTH_OBSTACLE";
                cmd.zone_name = closest_sector.zone;
                cmd.distance_m = closest_sector.dist;
                cmd.proximity = tier;
                cmd.pulse_hz = hz;

                if (closest_sector.zone == "Left Zone") {
                    cmd.front_left = std::max(cmd.front_left, pwm);
                    cmd.navigation_hint = "Veer right";
                } else if (closest_sector.zone == "Center Zone") {
                    cmd.front_left = std::max(cmd.front_left, pwm);
                    cmd.front_right = std::max(cmd.front_right, pwm);
                    cmd.navigation_hint = "Stop or step around";
                } else {
                    cmd.front_right = std::max(cmd.front_right, pwm);
                    cmd.navigation_hint = "Veer left";
                }
            }

            // 3. Overhead / low-ceiling / low-branch hazard (< 3.0m)
            if (depth_scan.overhead_min_m <= 3.0) {
                int pwm = (depth_scan.overhead_min_m < 1.5) ? 100 : 70;
                int hz = (depth_scan.overhead_min_m < 1.5) ? -1 : 5;
                cmd.front_left = std::max(cmd.front_left, pwm);
                cmd.front_right = std::max(cmd.front_right, pwm);

                if (depth_scan.overhead_min_m <= cmd.distance_m + 0.25) {
                    cmd.primary_label = "overhead hazard";
                    cmd.hazard_type = "OVERHEAD";
                    cmd.zone_name = "Overhead";
                    cmd.distance_m = depth_scan.overhead_min_m;
                    cmd.proximity = (pwm == 100) ? "IMMEDIATE" : "CAUTION";
                    cmd.pulse_hz = hz;
                    cmd.navigation_hint = "Low overhead hazard, duck or stop";
                }
            }

            // 4. Curb / stair drop-off warning -> Lower hip motors (slight 35% hum -> 70% -> 100%)
            auto curbPwm = [](double dist_m, int& mode_out) -> int {
                if (dist_m < 0.75) {
                    mode_out = std::max(mode_out, 3);
                    return 100;
                } else if (dist_m < 1.05) {
                    mode_out = std::max(mode_out, 2);
                    return 70;
                } else if (dist_m <= 4.0) {
                    mode_out = std::max(mode_out, 1);
                    return 35;  // Slight lower-hip hum for curb awareness
                }
                return 0;
            };

            if (depth_scan.curb_drop_left) {
                cmd.lower_left = curbPwm(depth_scan.curb_left_dist_m, cmd.lower_mode);
            }
            if (depth_scan.curb_drop_right) {
                cmd.lower_right = curbPwm(depth_scan.curb_right_dist_m, cmd.lower_mode);
            }

            if (depth_scan.curb_drop_left || depth_scan.curb_drop_right) {
                double min_curb = std::min(depth_scan.curb_left_dist_m, depth_scan.curb_right_dist_m);
                if (cmd.hazard_type == "CLEAR" || min_curb < 0.90) {
                    cmd.primary_label = "curb drop-off";
                    cmd.hazard_type = "CURB_DROP";
                    cmd.distance_m = min_curb;
                    cmd.proximity = (min_curb < 1.2) ? "IMMEDIATE" : (min_curb <= 2.0 ? "CAUTION" : "HUM");
                    if (depth_scan.curb_drop_left && depth_scan.curb_drop_right) {
                        cmd.zone_name = "Ahead";
                        cmd.navigation_hint = "Curb drop-off ahead";
                    } else if (depth_scan.curb_drop_left) {
                        cmd.zone_name = "Left Curb";
                        cmd.navigation_hint = "Curb drop-off on left, step right";
                    } else {
                        cmd.zone_name = "Right Curb";
                        cmd.navigation_hint = "Curb drop-off on right, step left";
                    }
                }
            }
        }

        return cmd;
    }

    // Generates a cooldown-gated spoken alert for the highest-risk hazard
    std::string buildSpeechAnnouncement(const HapticCommand& cmd, bool& out_should_speak) {
        out_should_speak = false;
        if (cmd.hazard_type == "CLEAR") {
            return "";
        }

        auto now = std::chrono::steady_clock::now();
        std::string key = cmd.hazard_type + "_" + cmd.primary_label + "_" + cmd.zone_name;

        auto it = last_spoken_time_.find(key);
        if (it != last_spoken_time_.end()) {
            auto elapsed_sec = std::chrono::duration_cast<std::chrono::seconds>(
                now - it->second).count();
            if (elapsed_sec < speech_cooldown_sec_) {
                return "";
            }
        }

        last_spoken_time_[key] = now;
        out_should_speak = true;

        std::ostringstream speech;
        speech << cmd.primary_label << " in " << cmd.zone_name;
        if (cmd.distance_m < 50.0) {
            speech << " at " << std::fixed << std::setprecision(1) << cmd.distance_m << " meters";
        }
        speech << ". " << cmd.navigation_hint << ".";
        return speech.str();
    }

    // Formats structured haptic payload for ROS 2 / HUD parsing
    std::string serializeHapticMessage(const HapticCommand& cmd) const {
        std::ostringstream ss;
        ss << "FL:" << cmd.front_left
           << "|FR:" << cmd.front_right
           << "|LL:" << cmd.lower_left
           << "|LR:" << cmd.lower_right
           << "|HZ:" << cmd.pulse_hz
           << "|LMODE:" << cmd.lower_mode
           << "|HAZARD:" << cmd.hazard_type
           << "|LABEL:" << cmd.primary_label
           << "|ZONE:" << cmd.zone_name
           << "|DIST:" << std::fixed << std::setprecision(2)
           << (cmd.distance_m < 50.0 ? cmd.distance_m : -1.0)
           << "|HINT:" << cmd.navigation_hint
           << "|BBOX:" << cmd.primary_x << "," << cmd.primary_y << ","
           << cmd.primary_w << "," << cmd.primary_h;
        return ss.str();
    }

    // Formats a visual terminal simulation of the 4 buzzing vest motors
    std::string formatBuzzSimulation(const HapticCommand& cmd) const {
        auto bar = [](int pwm) {
            int filled = (pwm + 10) / 20;
            filled = std::clamp(filled, 0, 5);
            return "[" + std::string(filled, '#') + std::string(5 - filled, '.') + "] " +
                   std::to_string(pwm) + "%";
        };
        std::string upper_mode = (cmd.pulse_hz < 0) ? "CONT"
                               : (cmd.pulse_hz > 0) ? (std::to_string(cmd.pulse_hz) + "Hz")
                                                    : "IDLE";
        std::string lower_str = (cmd.lower_mode == 1) ? "LOW HUM"
                              : (cmd.lower_mode == 2) ? "5Hz"
                              : (cmd.lower_mode == 3) ? "CONT" : "IDLE";
        std::ostringstream out;
        out << "VEST BUZZ (SHLDR:" << upper_mode << " HIP:" << lower_str << ") | "
            << "FL " << bar(cmd.front_left) << "  "
            << "FR " << bar(cmd.front_right) << "  "
            << "LL " << bar(cmd.lower_left) << "  "
            << "LR " << bar(cmd.lower_right)
            << " | " << cmd.hazard_type << ": " << cmd.navigation_hint;
        return out.str();
    }

private:
    int frame_width_;
    int frame_height_;
    double min_confidence_;
    int speech_cooldown_sec_;
    double camera_height_m_;
    double camera_pitch_rad_;
    double camera_vfov_rad_;
    std::unordered_map<std::string, std::chrono::steady_clock::time_point> last_spoken_time_;
};

#ifdef USE_ROS2
class NeuroLensRosNode : public rclcpp::Node {
public:
    NeuroLensRosNode() : Node("neurolens_bridge_node"), bridge_(640, 640, 45.0, 4) {
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", 10,
            std::bind(&NeuroLensRosNode::onCameraFrame, this, std::placeholders::_1));

        depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/depth/image_raw", 10,
            std::bind(&NeuroLensRosNode::onDepthFrame, this, std::placeholders::_1));

        detection_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/neurolens/detections", 10,
            std::bind(&NeuroLensRosNode::onDetectionsReceived, this, std::placeholders::_1));

        haptic_pub_ = this->create_publisher<std_msgs::msg::String>("/neurolens/haptics", 10);
        speech_pub_ = this->create_publisher<std_msgs::msg::String>("/neurolens/speech", 10);

        last_depth_time_ = std::chrono::steady_clock::now();
        watchdog_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(500),
            std::bind(&NeuroLensRosNode::onWatchdogTick, this));

        RCLCPP_INFO(this->get_logger(), "NeuroLens C++ bridge node started (3D depth + multi-object).");
    }

private:
    void onCameraFrame(const sensor_msgs::msg::Image::SharedPtr msg) {
        RCLCPP_INFO_ONCE(this->get_logger(),
            "Receiving /camera/image_raw (%ux%u, %s)",
            msg->width, msg->height, msg->encoding.c_str());
    }

    void onDepthFrame(const sensor_msgs::msg::Image::SharedPtr msg) {
        if (msg->encoding != "32FC1") {
            return;
        }
        size_t expected_bytes = static_cast<size_t>(msg->width) * msg->height * sizeof(float);
        if (msg->data.size() < expected_bytes) {
            return;
        }

        depth_width_ = static_cast<int>(msg->width);
        depth_height_ = static_cast<int>(msg->height);
        latest_depth_.resize(static_cast<size_t>(depth_width_) * depth_height_);
        std::memcpy(latest_depth_.data(), msg->data.data(), expected_bytes);

        latest_depth_scan_ = bridge_.analyzeDepthFrame(
            latest_depth_.data(), depth_width_, depth_height_);
        last_depth_time_ = std::chrono::steady_clock::now();
        depth_received_ = true;

        RCLCPP_INFO_ONCE(this->get_logger(),
            "Receiving /camera/depth/image_raw (%dx%d, 32FC1)",
            depth_width_, depth_height_);

        publishFusedDecision(latest_detections_);
    }

    void onDetectionsReceived(const std_msgs::msg::String::SharedPtr msg) {
        latest_detections_ = bridge_.parseDetectionBatch(msg->data);

        if (depth_received_ && !latest_depth_.empty()) {
            for (auto& det : latest_detections_) {
                if (det.metric_depth_m < 0.0) {
                    det.metric_depth_m = bridge_.sampleBoxDepth(
                        latest_depth_.data(), depth_width_, depth_height_, det);
                }
            }
        }

        publishFusedDecision(latest_detections_);
    }

    void publishFusedDecision(const std::vector<Detection>& detections) {
        HapticCommand cmd = bridge_.computeFusedHapticCommand(detections, latest_depth_scan_);

        std_msgs::msg::String haptic_msg;
        haptic_msg.data = bridge_.serializeHapticMessage(cmd);
        haptic_pub_->publish(haptic_msg);

        if (cmd.hazard_type != "CLEAR" || cmd.lower_mode > 0) {
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 500,
                "%s", bridge_.formatBuzzSimulation(cmd).c_str());
        }

        bool should_speak = false;
        std::string speech_text = bridge_.buildSpeechAnnouncement(cmd, should_speak);
        if (should_speak) {
            std_msgs::msg::String speech_msg;
            speech_msg.data = speech_text;
            speech_pub_->publish(speech_msg);
            RCLCPP_INFO(this->get_logger(), "SPEAK: %s", speech_text.c_str());
        }
    }

    void onWatchdogTick() {
        if (!depth_received_) {
            return;
        }
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - last_depth_time_).count();
        if (elapsed_ms > 500) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "WATCHDOG FAULT: /camera/depth/image_raw stalled (%ld ms)", elapsed_ms);
        }
    }

    NeuroLensBridge bridge_;
    std::vector<float> latest_depth_;
    int depth_width_ = 0;
    int depth_height_ = 0;
    bool depth_received_ = false;
    DepthScanResult latest_depth_scan_;
    std::vector<Detection> latest_detections_;
    std::chrono::steady_clock::time_point last_depth_time_;

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr detection_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr haptic_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr speech_pub_;
    rclcpp::TimerBase::SharedPtr watchdog_timer_;
};
#endif

int main(int argc, char* argv[]) {
#ifdef USE_ROS2
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<NeuroLensRosNode>());
    rclcpp::shutdown();
    return 0;
#else
    (void)argc;
    (void)argv;

    NeuroLensBridge bridge(640, 640, 45.0, 4);
    DepthScanResult empty_depth;
    std::string line;

    while (std::getline(std::cin, line)) {
        auto detections = bridge.parseDetectionBatch(line);
        HapticCommand cmd = bridge.computeFusedHapticCommand(detections, empty_depth);
        std::cout << bridge.formatBuzzSimulation(cmd) << "\n";

        bool should_speak = false;
        std::string speech_text = bridge.buildSpeechAnnouncement(cmd, should_speak);
        if (should_speak) {
            std::cout << "SPEECH: " << speech_text << "\n";
        }
        std::cout.flush();
    }
    return 0;
#endif
}