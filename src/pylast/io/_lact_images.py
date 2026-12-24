"""Instrument and camera rows for the LACT ROOT writer."""

import math

import numpy as np


def _vector(obj, name, dtype=np.float32):
    """Own the data before the native event source advances to the next event."""
    value = getattr(obj, name, None)
    if value is None:
        return np.empty(0, dtype=dtype)
    return np.array(value, dtype=dtype, copy=True).reshape(-1)


def telescope_rows(subarray):
    """Return detector positions and camera geometry in native pixel order (m)."""
    telescopes = getattr(subarray, "tels", {})
    positions = getattr(subarray, "tel_positions", {})
    rows = []
    for tel_id in sorted(positions.keys() | telescopes.keys()):
        telescope = telescopes.get(tel_id)
        optics = getattr(telescope, "optics", None)
        camera = getattr(telescope, "camera", None)
        geometry = getattr(camera, "geometry", None)
        position = positions.get(tel_id, (math.nan,) * 3)
        x = _vector(geometry, "pix_x")
        y = _vector(geometry, "pix_y")
        area = _vector(geometry, "pix_area")
        if x.size != y.size or area.size not in (0, x.size):
            raise ValueError(f"Inconsistent camera geometry for telescope {tel_id}")
        rows.append(dict(
            tel_id=int(tel_id), pos_x=position[0], pos_y=position[1], pos_z=position[2],
            focal_length=getattr(optics, "effective_focal_length", math.nan),
            focal_length_nominal=getattr(optics, "equivalent_focal_length", math.nan),
            mirror_area=getattr(optics, "mirror_area", math.nan),
            camera=getattr(geometry, "camera_name", getattr(camera, "camera_name", "")),
            n_pixels=x.size,
            camera_rotation=math.degrees(getattr(geometry, "cam_rotation", math.nan)),
            pix_x=x, pix_y=y, pix_area=area,
        ))
    return rows


def _parameters(camera):
    params = getattr(camera, "image_parameters", None)
    hillas = getattr(params, "hillas", None)
    leakage = getattr(params, "leakage", None)
    concentration = getattr(params, "concentration", None)
    morphology = getattr(params, "morphology", None)
    charge = getattr(params, "intensity", None)
    size = getattr(hillas, "intensity", math.nan)
    row = dict(
        image_valid=math.isfinite(size) and size > 0,
        intensity=size,
        skewness=getattr(hillas, "skewness", math.nan),
        kurtosis=getattr(hillas, "kurtosis", math.nan),
        n_pixels_clean=getattr(morphology, "n_pixels", 0),
        n_islands=getattr(morphology, "n_islands", 0),
    )
    for name in ("x", "y", "r", "phi", "length", "width", "psi"):
        key = "cog_" + name if name in ("x", "y", "r", "phi") else name
        row[key] = math.degrees(getattr(hillas, name, math.nan))
    for width in (1, 2):
        row[f"leakage_pixels_{width}"] = getattr(leakage, f"pixels_width_{width}", math.nan)
        row[f"leakage_charge_{width}"] = getattr(leakage, f"intensity_width_{width}", math.nan)
    for name in ("concentration_cog", "concentration_core", "concentration_pixel"):
        row[name] = getattr(concentration, name, math.nan)
    for name in ("small", "medium", "large"):
        row[f"n_islands_{name}"] = getattr(morphology, f"n_{name}_islands", 0)
    for name in ("max", "mean", "std", "skewness", "kurtosis"):
        row[f"charge_{name}"] = getattr(charge, f"intensity_{name}", math.nan)
    return row


def _eventshow_peak_sample(samples, c1, dl0):
    # LactRealCalibrator copies C1.pe to DL0 in double precision. Match this
    # exact copy, before the DL1 float cast, without assuming a gain threshold.
    pe = np.asarray(getattr(c1, "pe", None))
    factor = np.asarray(getattr(c1, "count_to_pe", None))
    valid = np.asarray(getattr(c1, "valid", None), dtype=bool)
    image = np.asarray(getattr(dl0, "image", None))
    if (image.ndim != 1 or samples.shape != (2, image.size)
            or any(a.shape != samples.shape for a in (pe, factor, valid))):
        return np.empty(0, dtype=np.float32)
    high, low = valid & (factor > 0) & np.isfinite(image) & (pe == image)
    # Equal charges do not identify a gain. Keep a common PeakPos only.
    result = np.full(image.size, np.nan, dtype=np.float32)
    use_high = high & (~low | (samples[0] == samples[1]))
    use_low = low & ~high
    result[use_high] = samples[0, use_high]
    result[use_low] = samples[1, use_low]
    return result if np.isfinite(result).any() else np.empty(0, dtype=np.float32)


def _peak_sample(c1, r1, dl0):
    # C1 stores both gains. Only the selected gain belongs to the DL0 image.
    samples = getattr(c1, "peak_sample", None)
    gains = getattr(r1, "gain_selection", None)
    if samples is None:
        return np.empty(0, dtype=np.float32)
    samples = np.asarray(samples)
    if gains is None:
        return _eventshow_peak_sample(samples, c1, dl0)
    gains = np.asarray(gains, dtype=int).reshape(-1)
    if samples.ndim != 2 or samples.shape[1] != gains.size:
        return np.empty(0, dtype=np.float32)
    valid = (gains >= 0) & (gains < samples.shape[0])
    result = np.full(gains.size, np.nan, dtype=np.float32)
    result[valid] = samples[gains[valid], np.flatnonzero(valid)]
    return result


def _pixel_times(dl1, dl0, r1, c1, timing, axis, *, timing_only=False, simulated=True):
    """Keep native DL0/DL1 untouched. ROOT camera times share the first p.e. as zero."""
    first = timing.get("time_first_ns", math.nan)
    # Subtract in double precision before casting to the ROOT vector type.
    extracted = _vector(dl0, "peak_time", np.float64)
    if not extracted.size:
        extracted = _vector(dl1, "peak_time", np.float64)
    # Measured C1 times are already relative to the start of the readout.
    relative = (extracted - first if simulated else extracted).astype(np.float32)
    if axis is None:
        # Integrated LACT_sim images carry the producer's sampled peak, not
        # a waveform centroid. Measured C1 can supply a sample without a clock.
        return _peak_sample(c1, r1, dl0), relative, np.empty(0, np.float32)

    wave = np.asarray(r1.waveform)
    if wave.ndim != 2 or not wave.shape[1]:
        raise ValueError("Expected a pixel by sample waveform")
    if timing_only:
        # R1 differs from the recorded mV by a constant positive factor.
        # It cancels in the weighted time and does not change the maximum.
        wave = np.where(np.isfinite(wave) & (wave > 0), wave, 0.)
    index = wave.argmax(axis=1)
    signal = wave[np.arange(len(index)), index] > 0
    sample = np.where(signal, index, np.nan).astype(np.float32)
    peak = np.full(len(index), np.nan, dtype=np.float32)
    centers = np.asarray(axis.get("time_centers_ns", ()), dtype=np.float64)
    if centers.size:
        if centers.shape != (wave.shape[1],):
            raise ValueError("Waveform time axis and sample count disagree")
        # Centers include the pre-trigger window. Their origin may be the
        # first p.e., image mean, or another camera reference.
        reference = (axis["reference_time_ns"] if timing_only else
                     timing.get("reference_time_ns", axis.get("reference_time_ns", math.nan)))
        centers = centers + (reference - first)
        peak[signal] = centers[index[signal]]
    if timing_only:
        mean = np.full(len(index), np.nan)
        if centers.size:
            np.divide(wave @ centers, wave.sum(axis=1), out=mean, where=signal)
        return sample, peak, mean.astype(np.float32)
    # The native waveform extractor reports the weighted mean in peak_time.
    return sample, peak, relative


def live_pixel_timing(event, source, timings):
    """Use the same pixel clock for raw event plots and ROOT export."""
    dl1 = getattr(getattr(event, "dl1", None), "tels", {})
    dl0 = getattr(getattr(event, "dl0", None), "tels", {})
    r1 = getattr(getattr(event, "r1", None), "tels", {})
    c1 = getattr(getattr(event, "c1", None), "tels", {})
    simulated = getattr(event, "simulation", None) is not None
    timing_only = getattr(source, "use_waveforms", None) == "timing"
    get_axis = getattr(source, "get_waveform_timing", None)
    result = {}
    for tid in dl1.keys() | dl0.keys() | (r1.keys() if simulated else set()):
        timing = timings.get(tid, {})
        axis = None
        if simulated and getattr(r1.get(tid), "waveform", None) is not None:
            if timing_only:
                axis = source.get_waveform_timing(event, tid, observation=timing)
            else:
                axis = get_axis(int(event.event_id), tid) if get_axis else {}
        sample, peak, mean = _pixel_times(
            dl1.get(tid), dl0.get(tid), r1.get(tid), c1.get(tid), timing, axis,
            timing_only=timing_only, simulated=simulated)
        result[tid] = dict(peak_time=peak, mean_time=mean, peak_sample=sample)
    return result


def _pixels(dl1, dl0, mc, r1, times):
    charge = _vector(dl1, "image")
    if not charge.size:
        charge = _vector(dl0, "image")
    # A DL0-only camera contributes no pixels to a DL1 image. A parameter-only
    # DL1 row, however, cannot tell us which pixels were retained.
    clean = np.zeros(charge.size, dtype=bool) if dl1 is None else _vector(dl1, "mask", bool)
    truth = _vector(mc, "true_image_pe")
    if not truth.size:
        truth = _vector(mc, "true_image")
    for source in (dl1, dl0, r1, mc):
        saturated = _vector(source, "saturation_mask", bool)
        if saturated.size:
            break
    return dict(
        charge=charge, **times,
        clean_mask=clean, saturation_mask=saturated,
        mc_charge=truth,
    )


def image_rows(event, *, write_images, source=None):
    """Return DL1 scalars and optional pixel vectors keyed by native telescope ID."""
    dl1 = getattr(getattr(event, "dl1", None), "tels", {})
    dl0 = getattr(getattr(event, "dl0", None), "tels", {})
    pointing = getattr(getattr(event, "pointing", None), "tels", {})
    simulation = getattr(getattr(event, "simulation", None), "tels", {})
    r1 = getattr(getattr(event, "r1", None), "tels", {})
    get_timing = getattr(source, "get_observation_timing", None)
    timings = get_timing(int(event.event_id)) if get_timing else {}
    if write_images:
        # Flat products already store relative times. Never rebase them again.
        get_pixels = getattr(source, "get_pixel_timing", None)
        times = get_pixels(event) if get_pixels else live_pixel_timing(event, source, timings)
    images, pixels = {}, {}
    for tel_id in sorted(dl1.keys() | dl0.keys()):
        timing = timings.get(tel_id, {})
        camera, calibrated = dl1.get(tel_id), dl0.get(tel_id)
        direction, mc = pointing.get(tel_id), simulation.get(tel_id)
        row = _parameters(camera)
        row.update(
            time_first_ns=timing.get("time_first_ns", math.nan),
            tel_pointing_alt=math.degrees(getattr(direction, "altitude", math.nan)),
            tel_pointing_az=math.degrees(getattr(direction, "azimuth", math.nan)) % 360,
            mc_intensity=getattr(mc, "true_image_sum_pe", getattr(mc, "true_image_sum", math.nan)),
            mc_impact=getattr(mc, "impact_parameter", math.nan),
            saturated=-1, n_saturated_pixels=-1, saturation_threshold_pe=math.nan,
        )
        for level in (camera, calibrated, r1.get(tel_id), mc):
            threshold = getattr(level, "saturation_threshold_pe", None)
            if threshold is not None:
                row["saturation_threshold_pe"] = float(threshold)
            flag = getattr(level, "is_saturated", None)
            count = getattr(level, "n_saturated_pixels", None)
            if count is None:  # Sources prior to v0.6 may only have the mask.
                mask = getattr(level, "saturation_mask", None)
                if mask is not None and np.size(mask):
                    count = np.count_nonzero(mask)
            if count is not None:
                row.update(saturated=int(count > 0), n_saturated_pixels=int(count))
                break
            if flag is not None:
                row["saturated"] = int(flag)
        if write_images:
            pix = _pixels(camera, calibrated, mc, r1.get(tel_id), times.get(tel_id, {}))
            if len({values.size for values in pix.values() if values.size}) > 1:
                raise ValueError(f"Inconsistent pixel vector lengths for telescope {tel_id}")
            if pix["saturation_mask"].size:
                count = int(np.count_nonzero(pix["saturation_mask"]))
                row.update(saturated=int(count > 0), n_saturated_pixels=count)
            pixels[int(tel_id)] = pix
        images[int(tel_id)] = row
    return images, pixels
