"""Flat LACT ROOT schema. Each branch has one owner, one ROOT type and a user flag."""

FORMAT_VERSION = "0.6"

# Section -> tree -> ordered branch specifications.  A leading * retains a
# branch in the compact user file. Types are ROOT leaf codes, strings or vectors.
SCHEMA = {
    "common": {
        "run": """
            *run_id/L subrun_id/I *data_type/str *format_version/str
            *created/str *n_events/L n_tel_events/L
        """,
    },
    "instrument": {
        "telescopes": """
            *tel_id/S *pos_x/F *pos_y/F *pos_z/F *focal_length/F focal_length_nominal/F
            *mirror_area/F camera/str *n_pixels/I camera_rotation/F *pix_x/vf *pix_y/vf pix_area/vf
        """,
    },
    "dl1": {
        "run": """
            *mjd_ref/I *site_lon/D *site_lat/D *site_alt/F site_approximate/B
            input_files/str calib_version/str cleaning/str sampling_interval/F
            atmosphere/str atm_alt/vf atm_depth/vf *mc_particle/str *mc_n_thrown/L
            *mc_corsika_version/str *mc_lact_sim_version/str *mc_lact_sim_commit/str *mc_config_id/str
            *mc_energy_min/F *mc_energy_max/F *mc_spectral_index/F *mc_area/F
            mc_core_radius_min/F mc_core_radius_max/F *mc_viewcone_min/F
            *mc_viewcone_max/F mc_nsb/str
        """,
        "events": """
            *time_ns/L *time/D *mjd_utc/D is_led/B
            *pointing_alt/F *pointing_az/F *pointing_ra/F *pointing_dec/F *n_images/S *n_images_valid/S
            *mc_energy/F *mc_alt/F *mc_az/F *mc_core_x/F *mc_core_y/F mc_h_first_int/F
            mc_x_max/F mc_shower_id/L mc_array_id/I mc_area_weight_m2/D
        """,
        "tel_events": """
            tel_pointing_alt/F tel_pointing_az/F *time_first_ns/D image_valid/O *intensity/F
            *cog_x/F *cog_y/F cog_r/F cog_phi/F *length/F *width/F *psi/F
            skewness/F kurtosis/F leakage_pixels_1/F leakage_pixels_2/F
            leakage_charge_1/F *leakage_charge_2/F concentration_cog/F
            concentration_core/F concentration_pixel/F *n_pixels_clean/I
            n_islands/I n_islands_small/I n_islands_medium/I n_islands_large/I
            charge_max/F charge_mean/F charge_std/F charge_skewness/F charge_kurtosis/F
            *saturated/B *n_saturated_pixels/I *saturation_threshold_pe/D mc_intensity/F mc_impact/F
        """,
    },
    "dl2": {
        "run": "reco_version/str *reco_method/str model_hash/str *cut_version/str",
        "events": """
            *reco_valid/O reco_status/S reco_reason/str image_cut_pass/B
            direction_valid/B energy_valid/B pid_valid/B
            *alt/F *az/F *ra/F *dec/F *offset/F *mc_dir_error/F *mc_core_error/F
            quality_proxy/F *core_x/F *core_y/F h_max/F x_max/F *n_images_used/S
            n_tels_direction/S n_tels_energy/S n_tels_pid/S *energy/F energy_tel_std/F
            *gammaness/F pass_quality/B pass_gammaness/B *passed/B gammaness_cut/F
            quality_proxy_cut/F
        """,
        "tel_events": """
            *used_in_reco/O used_in_direction/B used_in_energy/B used_in_pid/B
            *impact/F disp/F *tel_energy/F *tel_gammaness/F
        """,
    },
    "dl1_image": {
        "pixels": """
            *charge/vf *peak_time/vf *mean_time/vf peak_sample/vf *clean_mask/vb *saturation_mask/vb *mc_charge/vf
        """,
    },
}

KEYS = {
    "events": "*run_id/L *event_id/L",
    "tel_events": "*run_id/L *event_id/L *tel_id/S",
    "pixels": "*run_id/L *event_id/L *tel_id/S",
}

MODES = {
    "split": ("dl1_image", "dl1", "dl2"),
    "merged": ("merged",),
    "user": ("user",),
}
MODES["all"] = MODES["split"] + MODES["merged"] + MODES["user"]


def branches(product, write_images):
    """Build the split, merged and user trees from the same column definitions."""
    trees = {}
    for section, fields in SCHEMA.items():
        if section == "dl1_image" and not write_images:
            continue
        if product not in ("merged", "user") and section not in ("common", product):
            if section != "instrument" or product == "dl2":
                continue
        for tree, specs in fields.items():
            if tree not in trees:
                trees[tree] = {}
                specs = KEYS.get(tree, "") + " " + specs
            for item in specs.split():
                if product != "user" or item.startswith("*"):
                    name, kind = item.lstrip("*").split("/")
                    trees[tree][name] = kind
    return trees
