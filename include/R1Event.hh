/**
 * @file R1Event.hh
 * @author Zach Peng (zhipzhang@mail.ustc.edu.cn)
 * @brief 
 * @version 0.1
 * @date 2024-12-27
 * 
 * @copyright Copyright (c) 2024
 * 
 */
#pragma once
#include <unordered_map>
#include <optional>
#include "BaseTelContainer.hh"
#include <Eigen/Dense>
class R1Camera
{
    public:
        int n_pixels;
        int n_samples;
        Eigen::Matrix<double, -1, -1, Eigen::RowMajor> waveform;
        Eigen::VectorXi gain_selection;
        // Absolute time of the first waveform sample. Sources whose waveform
        // axis is already on a common array-wide time base leave this at zero;
        // sources that anchor each telescope independently (LACT ROOT with
        // waveform.time_reference=image_first) set it so extracted peak times
        // stay comparable across telescopes.
        double time_offset_ns = 0.0;
        Eigen::Vector<bool, -1> saturation_mask;
        std::optional<double> saturation_threshold_pe;
};
/**
 * @brief R1Event doing three steps:
 * 1. Select the gain channel by threshold
 * 2. Pedestal subtraction
 * 3. Convert the ADC counts to pe for each sample
 * 
 */
class R1Event: public BaseTelContainer<R1Camera>{
public:
    R1Event() = default;
};
