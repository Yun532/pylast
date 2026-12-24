// Convert the selected flat ROOT rows to the same native objects as an event source.
#include "ArrayEvent.hh"
#include "SubarrayDescription.hh"
// Share the inline profile singleton with libbasic_event and libreconstructor.
// nanobind otherwise gives this module a private, hidden copy.
#if defined(__GNUC__)
#pragma GCC visibility push(default)
#endif
#include "AtmosphereModel.hh"
#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace nb = nanobind;

namespace {
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

double value(const nb::dict& row, const char* field) {
    return row.contains(field) ? nb::cast<double>(row[field]) : missing;
}

double radians(const nb::dict& row, const char* field) {
    return value(row, field) * (std::numbers::pi / 180.);
}

int integer(const nb::dict& row, const char* field) {
    const auto v = nb::cast<std::int64_t>(row[field]);
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
        throw std::overflow_error(std::string(field) + " exceeds native int range");
    return static_cast<int>(v);
}

template <typename T>
Eigen::Vector<T, -1> vector_field(const nb::dict& row, const char* field, int count) {
    if (!row.contains(field) || nb::len(nb::handle(row[field].ptr())) == 0) return {};
    auto data = nb::cast<Eigen::Vector<T, -1>>(row[field]);
    if (data.size() != count)
        throw std::invalid_argument(std::string(field) + " length differs from n_pixels");
    return data;
}

void activate_atmosphere(const nb::dict& run) {
    TableAtmosphereModel profile;
    const int n = run.contains("atm_alt") ? nb::len(nb::handle(run["atm_alt"].ptr())) : 0;
    if (n) {
        profile.n_alt = n;
        profile.alt_km = vector_field<double>(run, "atm_alt", n) / 1000.;
        profile.thick = vector_field<double>(run, "atm_depth", n);
        if (n < 4 || profile.thick.size() != n || !profile.alt_km.allFinite() ||
            !profile.thick.allFinite() || (profile.thick.array() < 0).any())
            throw std::invalid_argument("Invalid atmospheric depth table");
        for (int i = 1; i < n; ++i)
            if (profile.alt_km[i] <= profile.alt_km[i-1] || profile.thick[i] > profile.thick[i-1])
                throw std::invalid_argument("Invalid atmosphere ordering");
        profile.input_filename = nb::cast<std::string>(run["atmosphere"]);
        profile.rho = profile.refidx_m1 = Eigen::VectorXd::Constant(n, missing);
    }
    // Copy assignment constructs the spline. Clear stale profiles on data
    // without an atmosphere so that Xmax cannot silently use an earlier run.
    TableAtmosphereModel::global_instance() = profile;
}

SubarrayDescription build_subarray(const nb::list& telescopes) {
    SubarrayDescription result{};
    for (auto item : telescopes) {
        const auto row = nb::cast<nb::dict>(item);
        const int id = integer(row, "tel_id"), n = integer(row, "n_pixels");
        const std::array<double, 3> position{value(row, "pos_x"), value(row, "pos_y"), value(row, "pos_z")};
        if (result.tel_positions.contains(id) || n < 0)
            throw std::invalid_argument("Duplicate telescope or invalid n_pixels");
        if (!n) {
            result.add_tel_pos(id, position);
            continue;
        }
        auto x = vector_field<double>(row, "pix_x", n);
        auto y = vector_field<double>(row, "pix_y", n);
        auto area = vector_field<double>(row, "pix_area", n);
        if (x.size() != n || y.size() != n || area.size() != n ||
            !x.allFinite() || !y.allFinite() || !area.allFinite() || area.minCoeff() <= 0)
            throw std::invalid_argument("Missing or invalid LACT camera geometry");
        TelescopeDescription tel{};
        auto& optics = tel.optics_description;
        optics.equivalent_focal_length = value(row, "focal_length_nominal");
        optics.effective_focal_length = value(row, "focal_length");
        optics.mirror_area = value(row, "mirror_area");
        const double focal = std::isfinite(optics.effective_focal_length) && optics.effective_focal_length > 0
            ? optics.effective_focal_length : optics.equivalent_focal_length;
        if (!std::isfinite(focal) || focal <= 0)
            throw std::invalid_argument("Missing or invalid LACT camera focal length");
        auto& camera = tel.camera_description;
        camera.camera_name = nb::cast<std::string>(row["camera"]);
        camera.camera_readout.camera_name = camera.camera_name;
        camera.camera_readout.n_pixels = n;
        // Flat LACT files already use pyLAST focal-plane coordinates and square pixels.
        auto& g = camera.camera_geometry;
        g = CameraGeometry(camera.camera_name, n, std::move(x), std::move(y), std::move(area),
                           Eigen::VectorXi::Constant(n, 2), radians(row, "camera_rotation"));
        g.pix_x_fov = g.pix_x / focal;
        g.pix_y_fov = g.pix_y / focal;
        g.pix_width_fov = g.pix_width / focal;
        result.add_telescope(id, std::move(tel), position);
    }
    return result;
}

ImageParameters parameters(const nb::dict& row) {
    ImageParameters p;
    p.hillas = {.length = radians(row, "length"), .width = radians(row, "width"),
                .psi = radians(row, "psi"), .x = radians(row, "cog_x"), .y = radians(row, "cog_y"),
                .skewness = value(row, "skewness"), .kurtosis = value(row, "kurtosis"),
                .intensity = value(row, "intensity"), .r = radians(row, "cog_r"),
                .phi = radians(row, "cog_phi"), .scale_ratio = missing};
    p.leakage = {value(row, "leakage_pixels_1"), value(row, "leakage_pixels_2"),
                 value(row, "leakage_charge_1"), value(row, "leakage_charge_2")};
    p.concentration = {value(row, "concentration_cog"), value(row, "concentration_core"),
                       value(row, "concentration_pixel")};
    p.morphology = {integer(row, "n_pixels_clean"), integer(row, "n_islands"),
                    integer(row, "n_islands_small"), integer(row, "n_islands_medium"),
                    integer(row, "n_islands_large")};
    p.intensity = {value(row, "charge_max"), value(row, "charge_mean"), value(row, "charge_std"),
                   value(row, "charge_skewness"), value(row, "charge_kurtosis")};
    return p;
}

int primary_id(const std::string& name) {
    if (name == "gamma") return 1;
    if (name == "positron") return 2;
    if (name == "electron") return 3;
    if (name == "proton") return 14;
    if (name == "helium") return 402;
    int id = 0;
    const char* end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data(), end, id);
    return parsed.ec == std::errc{} && parsed.ptr == end ? id : 0;
}

void restore_truth(SimulatedEvent& sim, const nb::dict& run, const nb::dict& row) {
    sim.shower_event_id = integer(row, "mc_shower_id");
    sim.array_id = integer(row, "mc_array_id");
    sim.area_weight_m2 = value(row, "mc_area_weight_m2");
    sim.has_explicit_area_weight = std::isfinite(sim.area_weight_m2);
    sim.shower = {.energy = value(row, "mc_energy"), .alt = radians(row, "mc_alt"),
                  .az = radians(row, "mc_az"), .core_x = value(row, "mc_core_x"),
                  .core_y = value(row, "mc_core_y"), .h_first_int = value(row, "mc_h_first_int"),
                  .x_max = value(row, "mc_x_max"), .h_max = missing, .starting_grammage = missing,
                  .shower_primary_id = primary_id(nb::cast<std::string>(run["mc_particle"]))};
}

using CameraSelection = std::unordered_map<int, std::optional<DL1Camera>>;

void add_camera(ArrayEvent& event, const nb::dict& row, const nb::dict& pixels,
                CameraSelection& calibrated, bool image_pe) {
    const int id = integer(row, "tel_id"), n = integer(row, "n_pixels");
    if (!event.pointing->add_tel(id, radians(row, "tel_pointing_az"), radians(row, "tel_pointing_alt")))
        throw std::invalid_argument("Duplicate telescope in event");
    const nb::int_ key(id);
    const auto pix = pixels.contains(key) ? nb::cast<nb::dict>(pixels[key]) : nb::dict();
    auto image = vector_field<float>(pix, "charge", n);
    auto peak = vector_field<float>(pix, "peak_time", n);
    auto mask = vector_field<bool>(pix, "clean_mask", n);
    auto saturated = vector_field<bool>(pix, "saturation_mask", n);
    std::optional<double> threshold;
    if (const double limit = value(row, "saturation_threshold_pe"); std::isfinite(limit))
        threshold = limit;
    if (event.simulation) {
        auto& sim = *event.simulation;
        auto& mc = *sim.add_tel(id);
        if (image_pe) mc.detector_image_pe = image.cast<double>();
        mc.impact_parameter = value(row, "mc_impact");
        mc.true_image_pe = vector_field<double>(pix, "mc_charge", n);
        mc.saturation_mask = saturated;
        mc.saturation_threshold_pe = threshold;
        double total = value(row, "mc_intensity");
        if (mc.true_image_pe.size()) {
            if (!mc.true_image_pe.allFinite() || mc.true_image_pe.minCoeff() < 0 ||
                mc.true_image_pe.maxCoeff() > std::numeric_limits<int>::max())
                throw std::invalid_argument("Invalid mc_charge");
            mc.true_image = mc.true_image_pe.array().round().cast<int>();
            total = mc.true_image.cast<double>().sum();
        }
        if (total > std::numeric_limits<int>::max())
            throw std::overflow_error("mc_intensity exceeds native int range");
        mc.true_image_sum = total >= 0 ? static_cast<int>(std::round(total)) : -1;
    }
    if (image.size()) {
        if (!event.dl0) event.dl0.emplace();
        event.dl0->add_tel(id, DL0Camera{image.cast<double>(), peak.cast<double>(), saturated, threshold});
    }
    auto& cleaned = calibrated[id];
    if (nb::cast<bool>(row["image_valid"]))
        cleaned = DL1Camera{parameters(row), std::move(image), std::move(peak),
                            std::move(mask), std::move(saturated), threshold};
}

ArrayEvent build_event(const nb::dict& run, const nb::dict& row,
                       const nb::list& images, const nb::dict& pixels, bool has_images) {
    ArrayEvent event;
    event.run_id = integer(row, "run_id");
    event.event_id = integer(row, "event_id");
    event.time_mjd = value(row, "mjd_utc");
    const auto ns = nb::cast<std::int64_t>(row["time_ns"]);
    if (ns < 0 || ns % 8 || ns / 1000000000 > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("time_ns is not representable by the native Rabbit clock");
    event.rabbit_time = static_cast<std::uint32_t>(ns / 1000000000);
    event.rabbit_tick = static_cast<std::uint32_t>((ns % 1000000000) / 8);
    if (const int led = integer(row, "is_led"); led >= 0) event.is_led = (led == 1);
    if (nb::cast<std::string>(run["data_type"]) == "mc") {
        restore_truth(event.simulation.emplace(), run, row);
        for (auto item : images)
            event.simulation->triggered_tels.push_back(integer(nb::cast<nb::dict>(item), "tel_id"));
    }
    event.pointing.emplace().set_array_pointing(radians(row, "pointing_az"), radians(row, "pointing_alt"));
    if (has_images && nb::len(images) == 0) event.dl0.emplace();
    // Native Hillas weights telescope pairs asymmetrically. Replay the same
    // container traversal as the LACT_sim source, Calibrator and ImageProcessor.
    // Even a camera rejected at cleaning participates in the DL0 iteration.
    CameraSelection calibrated;
    // A sampling clock may be present for timing only. In that case DL0
    // was built directly from observations.image_pe without a Calibrator.
    const bool image_pe = run.contains("_image_pe") && nb::cast<bool>(run["_image_pe"]);
    if (event.simulation && !image_pe && value(run, "sampling_interval") > 0) {
        std::unordered_map<int, nb::dict> readout;
        for (auto item : images) {
            auto camera = nb::cast<nb::dict>(item);
            if (!readout.emplace(integer(camera, "tel_id"), camera).second)
                throw std::invalid_argument("Duplicate telescope in readout");
        }
        for (const auto& [id, camera] : readout)
            add_camera(event, camera, pixels, calibrated, false);
    } else {
        for (auto item : images) add_camera(event, nb::cast<nb::dict>(item), pixels, calibrated, image_pe);
    }
    event.dl1.emplace();
    for (auto& [id, camera] : calibrated)
        if (camera) event.dl1->add_tel(id, std::move(*camera));
    return event;
}

// Restore the one named reconstruction selected by the writer. An unknown
// validity flag (-1) means the corresponding result was never produced.
void restore_dl2(ArrayEvent& event, const std::vector<std::string>& methods,
                 const nb::dict& row, const nb::list& images) {
    if (methods.empty() || methods.size() > 3)
        throw std::invalid_argument("Invalid reco_method");
    auto& dl2 = event.dl2.emplace();
    ReconstructedGeometry direction;
    ReconstructedEnergy energy;
    ReconstructedParticle particle;
    direction.is_valid = value(row, "direction_valid") == 1;
    direction.alt = radians(row, "alt");
    direction.az = radians(row, "az");
    direction.core_x = value(row, "core_x");
    direction.core_y = value(row, "core_y");
    direction.hmax = value(row, "h_max");
    direction.xmax = value(row, "x_max");
    direction.direction_error = radians(row, "mc_dir_error");
    energy.energy_valid = value(row, "energy_valid") == 1;
    energy.estimate_energy = value(row, "energy");
    energy.estimate_energy_std = value(row, "energy_tel_std");
    particle.is_valid = value(row, "pid_valid") == 1;
    particle.hadroness = 1 - value(row, "gammaness");
    for (auto item : images) {
        const auto image = nb::cast<nb::dict>(item);
        const int id = integer(image, "tel_id");
        if (value(image, "used_in_direction") == 1) direction.telescopes.push_back(id);
        if (value(image, "used_in_energy") == 1) energy.telescopes.push_back(id);
        if (value(image, "used_in_pid") == 1) particle.telescopes.push_back(id);
        const double impact = value(image, "impact");
        auto& tel = dl2.tels[id];
        if (std::isfinite(impact)) tel.impact_parameters[methods[0]] = {impact, missing};
        tel.estimate_disp = radians(image, "disp");
        tel.estimate_energy = value(image, "tel_energy");
        if (methods.size() > 1 && methods[1] == "EnergyRegressor")
            tel.estimate_energy = tel.estimate_energy > 0 ? std::log10(tel.estimate_energy) : missing;
        tel.estimate_hadroness = 1 - value(image, "tel_gammaness");
    }
    if (value(row, "direction_valid") >= 0) dl2.add_geometry(methods[0], direction);
    if (methods.size() > 1 && value(row, "energy_valid") >= 0) dl2.add_energy(methods[1], energy);
    if (methods.size() > 2 && value(row, "pid_valid") >= 0) dl2.add_particle(methods[2], particle);
}
} // namespace

NB_MODULE(_pylast_lact_reader, m) {
    m.def("activate_atmosphere", &activate_atmosphere);
    m.def("build_subarray", &build_subarray);
    m.def("build_event", &build_event);
    m.def("restore_dl2", &restore_dl2);
}
