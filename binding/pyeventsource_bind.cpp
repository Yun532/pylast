#include "EventSource.hh"
#include "SimulationConfiguration.hh"
#include "nanobind/nanobind.h"
#include "nanobind/eigen/dense.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/vector.h"
#include "nanobind/stl/unordered_map.h"
#include "nanobind/stl/pair.h"
#include "nanobind/make_iterator.h"
#include "nanobind/stl/optional.h"
#include "LoggerInitialize.hh"
#include "LactEventSource.hh"
#include "LactRealEventSource.hh"
#include "RootEventSource.hh"
#include "SimtelEventSource.hh"
#include <cmath>
#include <stdexcept>
namespace nb = nanobind;

NB_MODULE(_pyeventsource, m){
    nb::class_<EventSource>(m, "EventSource")
        .def_ro("input_filename", &EventSource::input_filename)
        .def_ro("is_stream", &EventSource::is_stream)
        .def_ro("max_events", &EventSource::max_events)
        .def_ro("allowed_tels", &EventSource::allowed_tels)
        .def_ro("simulation_config", &EventSource::simulation_config)
        .def_ro("atmosphere_model", &EventSource::atmosphere_model)
        .def("load_atmosphere_model", &EventSource::load_atmosphere_model, nb::arg("filename"))
        .def_ro("metaparam", &EventSource::metaparam)
        .def_prop_ro("subarray", [](EventSource& self) -> SubarrayDescription& {
            if (!self.subarray.has_value()) {
                throw std::runtime_error("EventSource has no subarray description");
            }
            return *self.subarray;
        }, nb::rv_policy::reference_internal)
        .def_ro("statistics", &EventSource::statistics)
        .def("load_simulated_showers", &EventSource::load_all_simulated_showers)
        .def("__iter__",
            [](EventSource &source) {
                return nb::make_iterator<nb::rv_policy::move>(
                    nb::type<EventSource>(),
                    "EventSourceIterator",
                    source.begin(),
                    source.end()
                );
            }, nb::keep_alive<0, 1>());
    nb::class_<SimulationConfiguration>(m, "SimulationConfiguration")
        .def(nb::init<>())
        .def_ro("run_number", &SimulationConfiguration::run_number)
        .def_ro("corsika_version", &SimulationConfiguration::corsika_version)
        .def_ro("simtel_version", &SimulationConfiguration::simtel_version)
        .def_ro("energy_range_min", &SimulationConfiguration::energy_range_min)
        .def_ro("energy_range_max", &SimulationConfiguration::energy_range_max)
        .def_ro("prod_site_B_total", &SimulationConfiguration::prod_site_B_total)
        .def_ro("prod_site_B_declination", &SimulationConfiguration::prod_site_B_declination)
        .def_ro("prod_site_B_inclination", &SimulationConfiguration::prod_site_B_inclination)
        .def_ro("prod_site_alt", &SimulationConfiguration::prod_site_alt)
        .def_ro("spectral_index", &SimulationConfiguration::spectral_index)
        .def_ro("shower_prog_start", &SimulationConfiguration::shower_prog_start)
        .def_ro("shower_prog_id", &SimulationConfiguration::shower_prog_id)
        .def_ro("detector_prog_start", &SimulationConfiguration::detector_prog_start)
        .def_ro("detector_prog_id", &SimulationConfiguration::detector_prog_id)
        .def_ro("n_showers", &SimulationConfiguration::n_showers)
        .def_ro("shower_reuse", &SimulationConfiguration::shower_reuse)
        .def_ro("max_alt", &SimulationConfiguration::max_alt)
        .def_ro("min_alt", &SimulationConfiguration::min_alt)
        .def_ro("max_az", &SimulationConfiguration::max_az)
        .def_ro("min_az", &SimulationConfiguration::min_az)
        .def_ro("diffuse", &SimulationConfiguration::diffuse)
        .def_ro("max_viewcone_radius", &SimulationConfiguration::max_viewcone_radius)
        .def_ro("min_viewcone_radius", &SimulationConfiguration::min_viewcone_radius)
        .def_ro("max_scatter_range", &SimulationConfiguration::max_scatter_range)
        .def_ro("min_scatter_range", &SimulationConfiguration::min_scatter_range)
        .def_ro("core_pos_mode", &SimulationConfiguration::core_pos_mode)
        .def_ro("atmosphere", &SimulationConfiguration::atmosphere)
        .def_ro("corsika_iact_options", &SimulationConfiguration::corsika_iact_options)
        .def_ro("corsika_low_E_model", &SimulationConfiguration::corsika_low_E_model)
        .def_ro("corsika_high_E_model", &SimulationConfiguration::corsika_high_E_model)
        .def_ro("corsika_bunchsize", &SimulationConfiguration::corsika_bunchsize)
        .def_ro("corsika_wlen_min", &SimulationConfiguration::corsika_wlen_min)
        .def_ro("corsika_wlen_max", &SimulationConfiguration::corsika_wlen_max)
        .def_ro("corsika_low_E_detail", &SimulationConfiguration::corsika_low_E_detail)
        .def_ro("corsika_high_E_detail", &SimulationConfiguration::corsika_high_E_detail)
        .def("__repr__", &SimulationConfiguration::print);
    nb::class_<TableAtmosphereModel>(m, "TableAtmosphereModel")
        .def(nb::init<const std::string&>())
        .def(nb::init<int, double*, double*, double*, double*>())
        .def_ro("input_filename", &TableAtmosphereModel::input_filename)
        .def_ro("n_alt", &TableAtmosphereModel::n_alt)
        .def_ro("alt_km", &TableAtmosphereModel::alt_km)
        .def_ro("rho", &TableAtmosphereModel::rho)
        .def_ro("thick", &TableAtmosphereModel::thick)
        .def_ro("refidx_m1", &TableAtmosphereModel::refidx_m1)
        .def("__repr__", &TableAtmosphereModel::print);
    nb::class_<Metaparam>(m, "Metaparam")
        .def_ro("global_metadata", &Metaparam::global_metadata)
        .def_ro("tel_metadata", &Metaparam::tel_metadata)
        .def_ro("history", &Metaparam::history)
        .def_ro("tel_history", &Metaparam::tel_history);
    m.def("initialize_logger", &initialize_logger,
          nb::arg("log_level") = "info", 
          nb::arg("log_file") = "");
    m.def("shutdown_logger", &shutdown_logger);
    nb::class_<RootEventSource, EventSource>(m, "RootEventSource")
        .def(nb::init<const std::string&, int64_t, std::vector<int>, bool>(), nb::arg("filename"), nb::arg("max_events") = -1, nb::arg("subarray")=std::vector<int>{}, nb::arg("load_subarray_from_env")=false)
        .def_prop_ro("shower_array", &RootEventSource::get_shower_array)
        .def("__getitem__", &RootEventSource::operator[])
        .def("__repr__", [](RootEventSource& self) {
            return fmt::format("RootEventSource(filename={})", self.input_filename);
        });
    nb::class_<LactEventSource, EventSource>(m, "LactEventSource")
        .def(nb::init<const std::string&, int64_t, std::vector<int>, bool>(),
             nb::arg("filename"),
             nb::arg("max_events") = -1,
             nb::arg("subarray") = std::vector<int>{},
             nb::arg("load_simulated_showers") = false)
        .def(nb::init<const std::string&, int64_t, std::vector<int>, bool, bool, double, bool, bool>(),
             nb::arg("filename"),
             nb::arg("max_events") = -1,
             nb::arg("subarray") = std::vector<int>{},
             nb::arg("load_simulated_showers") = false,
             nb::arg("allow_legacy_cherenkov_alias") = false,
             nb::kw_only(), nb::arg("saturation_threshold_pe") = LactEventSource::default_saturation_threshold_pe,
             nb::arg("use_waveforms") = true, nb::arg("waveform_timing_only") = false)
        .def_prop_ro("waveform_clock", [](const LactEventSource& self) {
            nb::dict clock;
            if (const auto* cfg = self.get_waveform_config()) {
                clock["time_centers_ns"] = cfg->time_centers_ns;
                clock["time_bin_width_ns"] = cfg->time_bin_width_ns;
                clock["time_reference"] = cfg->time_reference;
                clock["template_time_reference"] = cfg->template_time_reference;
                clock["sample_unit"] = cfg->sample_unit;
            }
            return clock;
        })
        .def_prop_ro("saturation_threshold_pe", &LactEventSource::get_saturation_threshold_pe)
        .def_prop_ro("shower_array", &LactEventSource::get_shower_array)
        .def("__getitem__", &LactEventSource::operator[])
        .def("__len__", [](LactEventSource& self) {
            return self.event_count();
        })
        .def("get_trigger_timing", [](const LactEventSource& self,
                                       long long event_id) {
            nb::dict result;
            for (const auto& [telescope_id, timing] :
                 self.get_trigger_timing(event_id)) {
                nb::dict values;
                values["trigger_time_ns"] = timing.trigger_time_ns;
                values["trigger_first_time_ns"] =
                    timing.trigger_first_time_ns;
                values["trigger_max_multiplicity_time_ns"] =
                    timing.trigger_max_multiplicity_time_ns;
                values["trigger_diagnostics_available"] =
                    timing.trigger_diagnostics_available;
                values["geometric_delay_ns"] = timing.geometric_delay_ns;
                values["coincidence_time_ns"] = timing.coincidence_time_ns;
                result[nb::int_(telescope_id)] = values;
            }
            return result;
        }, nb::arg("event_id"))
        .def("get_observation_timing", [](const LactEventSource& self,
                                             long long event_id) {
            nb::dict result;
            for (const auto& [telescope_id, timing] :
                 self.get_observation_timing(event_id)) {
                nb::dict values;
                values["reference_time_ns"] = timing.reference_time_ns;
                if (std::isfinite(timing.waveform_reference_time_ns))
                    values["waveform_reference_time_ns"] = timing.waveform_reference_time_ns;
                values["time_first_ns"] = timing.time_first_ns;
                values["time_mean_ns"] = timing.time_mean_ns;
                values["time_rms_ns"] = timing.time_rms_ns;
                values["time_peak_ns"] = timing.time_peak_ns;
                values["geometric_delay_ns"] = timing.geometric_delay_ns;
                result[nb::int_(telescope_id)] = values;
            }
            return result;
        }, nb::arg("event_id"))
        .def("__repr__", [](LactEventSource& self) {
            return fmt::format("LactEventSource(filename={})", self.input_filename);
        });
    nb::class_<LactRealEventSource, EventSource>(m, "LactRealEventSource")
        .def(nb::init<const std::string&, const std::string&, int64_t, const std::string&>(),
             nb::arg("filename"), nb::arg("mapping_file"),
             nb::arg("max_events") = -1, nb::arg("config_str") = "{}")
        .def("__getitem__", &LactRealEventSource::operator[])
        .def("__len__", [](const LactRealEventSource& self) { return self.max_events; })
        .def_prop_ro("input_format", &LactRealEventSource::input_format)
        .def_prop_ro("telescope_id", &LactRealEventSource::telescope_id)
        .def("set_pointing", &LactRealEventSource::set_pointing,
             nb::arg("event"), nb::arg("altitude_deg"), nb::arg("azimuth_deg"));
    m.attr("LACT1EventSource") = m.attr("LactRealEventSource");
    nb::class_<SimtelEventSource, EventSource>(m, "SimtelEventSource")
        .def(nb::init<const std::string&, int64_t, std::vector<int>, bool>(), nb::arg("filename"), nb::arg("max_events") = -1, nb::arg("subarray")=std::vector<int>{}, nb::arg("load_simulated_showers")=false)
        .def_prop_ro("shower_array", &SimtelEventSource::get_shower_array)
        .def("__repr__", [](SimtelEventSource& self) {
            return fmt::format("SimtelEventSource(filename={})", self.input_filename);
        });
    
    m.def("write_statistics", RootHistogram::write_statistics, nb::arg("statistics"), nb::arg("filename"));
}
