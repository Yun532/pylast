/**
 * @file SimulatedCamera.hh
 * @author Zach Peng (zhipzhang@mail.ustc.edu.cn)
 * @brief  class to describe a simulated camera image
 * @version 0.1
 * @date 2024-12-06
 * 
 * @copyright Copyright (c) 2024
 * 
 */
 #pragma once

class ImageParameters;
#include "Eigen/Dense"
#include "TelImpactParameter.hh"
#include "spdlog/fmt/fmt.h"
#include "ImageParameters.hh"
#include <limits>
#include <optional>

class SimulatedCamera {
public:

    /**
     * @brief Sum intensity of the true image [p.e.]
     * 
     */
    int true_image_sum = 0;
    /**
     * @brief True image per pixel [p.e.]
     * 
     */
    Eigen::VectorXi true_image;
    Eigen::VectorXd true_image_pe;
    // LACT observations.image_pe, including the upstream detector response.
    // This field also exists for non-triggered cameras without waveforms.
    Eigen::VectorXd detector_image_pe;
    Eigen::Vector<bool, -1> saturation_mask;
    std::optional<double> saturation_threshold_pe;
    /**
     * @brief True Impact Parameter object.
     * 
     */
    double impact_parameter = std::numeric_limits<double>::quiet_NaN();
    /**
     * @brief Fake image with poisson noise added.
     * 
     */
    Eigen::VectorXd fake_image;
    Eigen::Vector<bool, -1> fake_image_mask; // Mask for the fake image
    Eigen::VectorXd pe_amplitude; // Amplitude of the photoelectrons
    Eigen::VectorXd pe_time; // Time of the photoelectrons
    double time_range_10_90 = std::numeric_limits<double>::quiet_NaN();

    ImageParameters image_parameters;
    //ImageParameters true_image;
    std::string print() const {
        return fmt::format("SimulatedCamera:\n"
                         "\ttrue_image_sum: {}\n"
                         "\ttrue_image: array of {} pixels\n"
                         "\timpact_parameter: ({:.2f})",
                         true_image_sum,
                         true_image.size(),
                         impact_parameter
                         );
    }

 };
