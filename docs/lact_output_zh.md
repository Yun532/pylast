# LACT 的 DL1、DL2 输出

在原有清洗和重建循环里调用 `LactDataWriter`。它直接写出 ROOT TTree，使用时需要当前 Python 环境能 `import ROOT`。原有 `DataWriter`、`RootEventSource` 和 FITS 导出接口保持原样。

| output_mode | 输出内容 |
| --- | --- |
| `"split"`（默认） | 分开写入 `dl1/`、`dl2/<reco_version>/` 和可选的 `dl1_image/` |
| `"merged"` | 在 `merged/<reco_version>/` 写一个完整文件，合并所有拆分版分支 |
| `"user"` | 在 `user/<reco_version>/` 写一个精简文件，去掉 LED 事件，保留未通过科学选择的事件 |
| `"all"` | 在同一次循环中生成以上三种输出 |

四种模式都支持 `write_images=False`，此时跳过像素数组和 `dl1_image` 文件，保留图像参数。仅写 `merged` 时也可保留全部像素。

## v0.6 运行与模拟信息

`run.format_version` 表示文件格式，`reco_version` 表示重建版本。v0.6 沿用 v0.5 的时间定义，增加饱和像素数和标记阈值。需要追踪 pyLAST 版本时，可在该批生产记录中保存 Git 提交号。

### 饱和标记

按原有 DL0、DL1 望远镜表写入。未形成 DL1 的 DL0 图像仍有一行；单独保存在 simulation 中的未触发图像不会增加表行。

| 字段 | 含义 |
|---|---|
| `tel_events.saturated` | 沿用原有字段名，对应相机的 `is_saturated`。1 有饱和像素，0 无饱和像素，−1 未提供标记。 |
| `tel_events.n_saturated_pixels` | 原始相机中已标记的像素总数，未知时为 −1。 |
| `tel_events.saturation_threshold_pe` | 模拟使用的 PE 阈值，默认 10000。硬件标记或未知时为 NaN。 |
| `pixels.saturation_mask` | 与 `charge` 顺序一致的像素布尔数组。未提供标记时为空数组。 |

拆分版的前三项写入 DL1，掩码写入 DL1 image。合并版和精简版均保留这四项。设置 `write_images=False` 时，只保留前三项。

### 像素电荷与模拟真值

合并版和拆分版 DL1 image 使用同一张 `pixels` 表。每行对应一台有读出记录的相机，向量按相机像素顺序排列。

| 分支 | 含义 |
|---|---|
| `charge` | 清洗前的像素电荷，单位 p.e.。从已处理的 DL1 图像取值，未形成有效图像时取 DL0。写文件时不重复积分。 |
| `mc_charge` | 模拟中的初级切伦科夫光电子真值，单位 p.e.，不含夜天光。实测无此真值。 |
| `clean_mask` | 清洗保留的像素。显示清洗图时使用 `charge * clean_mask`。 |

1115 和 0803 模拟样例都将 LACT_sim 的 `observations.image_pe` 按像素编号展开到 DL0。清洗、Hillas 参数、重建和写出的 `charge` 使用同一份电荷。触发镜保留完整相机，未触发镜不增加逐镜记录。按需选择 `LactEventSource` 的读取方式。

| `use_waveforms` | 有波形时的电荷和时间 | 是否调用 `Calibrator` |
|---|---|---|
| `"timing"` | 1115 样例。DL0 直接使用 `image_pe`，仅用 R1 波形计算像素时间。 | 否 |
| `False` | 跳过波形读取。DL0 使用 `image_pe`，峰时取自 `image_time_peak_ns`。 | 否 |
| `True`（默认） | 保留原有 R1 波形分析流程，由提取器计算电荷和积分窗口的加权时间。 | 是 |

输入没有波形树时，三种模式都使用 `image_pe`，不调用 `Calibrator`。例如 0803 样例没有波形均时。时间模式将电荷来源、峰时和均时的定义写入 `run.calib_version`，将采样间隔写入 `run.sampling_interval`，不增加树或分支。

`plot_raw_images` 默认的 `auto` 在原始模拟 ROOT 上优先使用 `observations.image_pe`，读回合并版时使用 `charge`。查看模拟真值用 `image_level="truth"`。旧版 1115 run 1001 样例的 `charge` 来自 `FullWaveFormExtractor` 对 30 个 4 ns 采样点的积分，可能与 `image_pe` 有差异。读回时保留原文件中的值。请根据运行记录判断电荷来源，文件格式版本只描述表结构。

### 相机时间

模拟事例的每台望远镜分别以首个切伦科夫光电子到达为 0 ns。实测相机只有在标定时给出 `sampling_interval_ns` 才能将采样序号换算成相对读出起点的 ns。两者都独立于事例的 Rabbit 时间和 UTC。

| 字段 | 含义 |
|---|---|
| `tel_events.time_first_ns` | 原始 `observations.time_first_ns`，即该镜在模拟事例时间轴上的零点，可为负。 |
| `pixels.peak_time` | 使用波形时取最大正振幅所在采样区间的中心时刻。跳过波形时取 LACT_sim 的 `image_time_peak_ns`。两者都减去该镜零点。 |
| `pixels.mean_time` | `"timing"` 模式在完整读出窗口内，用正振幅对采样中心时间加权。原波形标定流程沿用提取器选择的积分窗口。无波形时为空数组。 |
| `pixels.peak_sample` | 从 0 开始的峰值采样点编号。没有波形和原始峰位编号时为空数组。 |

比较不同望远镜时，按 `run_id, event_id, tel_id` 关联 `tel_events` 和 `pixels`，将各镜的 `time_first_ns` 加回局部时间。拆分版的零点在 DL1，像素时间在 DL1 image。缺少首光电子时刻时，无法换算的时间为 NaN。没有正信号的模拟像素也写 NaN。不要用首个非空像素的峰值代替首个光电子时刻。

采样中心时间取 `waveform_config.time_centers_ns + waveforms.reference_time_ns - observations.time_first_ns`。无波形参考时刻时按相机参考时刻和配置换算。1115 的采样窗口为 −20 至 +100 ns，间隔为 4 ns，第 0 个采样中心为 −18 ns，第 5 个为 +2 ns。使用窗口内的最大正振幅，不外推窗口外的峰值。波形无正值时，即使有 PE，三个像素时间量也写 NaN。

读取旧文件时先检查版本。v0.4 中 1115 波形样例的 `peak_time` 是模拟事例时间轴上的加权时间，对应 v0.5 的 `mean_time + time_first_ns`。0803 无波形样例的旧 `peak_time` 对应 v0.5 的 `peak_time + time_first_ns`。

| run 分支 | 来源 |
| --- | --- |
| `mc_corsika_version` | 优先使用 `metadata` 提供的生产日志版本字符串，未提供时读取模拟配置中的正值 |
| `mc_lact_sim_version` | LACT_sim 输入 ROOT 的 `config.producer_version`。保留 dirty 后缀，只有 source-tree 等占位符时留空 |
| `mc_lact_sim_commit` | 可从 git describe 版本识别的基准提交号，或显式提供的提交号 |
| `mc_config_id` | 显式配置编号，或对 `expanded_config_text` 中的配置项排序后计算 SHA-256。排除输入、输出、来源路径、源文件哈希和单独记录的生产版本 |

实测数据将上述模拟字段留空。配置哈希只标识展开的设置，外部配置文件的内容需另行归档。`atmosphere` 只记录文件名。对于缺少生产信息的模拟文件，按对应的输入卡和运行日志填写 `metadata`，不能从文件名推测版本。

## 实测单台

下面沿用已经创建的实测读取器 `source`、标定器 `calibrator`、图像处理器 `image_processor` 和 `PortableMonoReconstructor` 实例 `mono`。示例假设这台望远镜的内部编号为 0。

```python
import json
from pathlib import Path
from astropy.coordinates import EarthLocation
from pylast.io import LactDataWriter

# 从 pylast 仓库根目录读取阵列中心。
obs = json.loads(Path("config/real_data.json").read_text(encoding="utf-8"))["site"]
site = EarthLocation.from_geodetic(obs["longitude_deg"], obs["latitude_deg"], obs["height_m"])
# calibration_file 与创建 LactRealCalibrator 时传入的 LED 文件一致。
metadata = dict(
    site_approximate=obs["approximate"],
    calib_version=Path(calibration_file).name,
    cut_version=f"{mono.runtime.manifest['candidate_id']}/{mono.group}/{mono.branch}",
)

with LactDataWriter(
    source, "output", output_mode="merged", write_images=True,
    run_id=444, subrun_id=1, reco_version="mono_v3", location=site, metadata=metadata,
) as writer:
    for event in source:
        calibrator(event)
        image_processor(event)
        result = None
        if not event.is_led and event.dl1 is not None and 0 in event.dl1.tels:
            result = mono(event, telescope_id=0)
        writer(event, result)

print(writer.paths["merged"])
```

单台模型的返回表保留了方向、能量、分类分数和各项切选结果。即使最终未通过选择，也保留有效的重建值。若使用配置了单台模型的 `ShowerProcessor`，先调用 `processor(event)`，再传入本次的 `processor.last_portable_mono_result`。

`peak_sample` 取所选增益的采样点序号。eventShow 无 R1 时用 DL0 电荷与两路 C1 标定结果逐像素精确匹配。两路无法区分且峰位不同时该像素写 NaN。缺采样周期时不要由序号推算 `peak_time`。

## 单台和阵列的坐标

阵列中心采用东经 100.1387944444°、北纬 29.3576555556°、高度 4410 m。多台重建始终使用阵列中心。显式传入的 `location` 指定中心。省略时，实测 ROOT 优先读取输入 `run` 的有效 `site_lon/site_lat/site_alt`，缺失时使用默认中心。

单台重建默认按 `telescopes` 树中的 `tel_id` 或 `telescope_id` 匹配 `longitude_deg`、`latitude_deg` 和可选的 `height_m`。缺少逐台经纬度则使用阵列中心。缺少高度则沿用中心高度。程序不会在本机搜索 CSV。

如需使用自己的表，可向 `LactDataWriter` 传入以下两个可选参数。设备名由观测记录确定，即使文件复用同一内部编号也能选对设备。

```python
telescope_coordinates=Path("/path/to/telescope_coordinates.csv"),
telescope_names={source.telescope_id: device_name},
```

CSV 用 `latitude_deg,longitude_deg` 表示北纬和东经，可选填 `height_m`。至少提供 `telescope_name` 或 `tel_id` 一列作为键。数字编号必须与数据源内部编号一致。传入设备名时按名称查 CSV，未指定名称才按内部编号查。若输入 ROOT 已有相同设备名和有效经纬度，直接沿用。其余情况依次使用指定的 CSV、ROOT 对应编号的坐标和阵列中心。

`run.site_*` 仅记录阵列中心。逐台经纬度和 CSV 路径不写入 ROOT。原有 `telescopes.pos_x/pos_y/pos_z` 仍为阵列局部位置，参与几何重建。

## 事例时间与指向

以下字段都在 `events` 树里。合并版和精简版同时包含 DL1 和 DL2 两组字段。

| 拆分文件 | 分支 | 含义 |
| --- | --- | --- |
| DL1 | `time_ns` | TAI 纳秒整数，等于 `RabbitTime × 10⁹ + Rabbittime × 8`，保留 8 ns 计数精度 |
| DL1 | `time` | 相对 `run.mjd_ref` 的 TAI 秒。跨天分片可通过 `metadata={"mjd_ref": ...}` 统一零点 |
| DL1 | `mjd_utc` | 事例的 UTC 修正儒略日，单位为天，Double_t |
| DL1 | `pointing_alt`、`pointing_az` | 望远镜指向的高度角和方位角，单位为度 |
| DL1 | `pointing_ra`、`pointing_dec` | 事例时刻指向的 ICRS 赤经、赤纬，单位为度，Float_t |
| DL2 | `ra`、`dec` | 事例重建方向的 ICRS 赤经、赤纬，单位为度 |

写文件时把 `time_ns` 拆为整秒和秒内部分，由 Astropy 的 `unix_tai` 转为 UTC。2026 年 2 月这批观测的 TAI 比 UTC 快 37 秒。读取 `mjd_utc` 时无需再减 37 秒。高精度联合匹配使用 `time_ns`。

对有时间戳的实测事例，原始 `eventShow` 两个 Rabbit 分支可以用整数运算精确还原。保留 `time_ns` 的 int64 类型，避免先转为浮点秒。

```python
RabbitTime, ns_in_second = divmod(time_ns, 1_000_000_000)
Rabbittime = ns_in_second // 8
```

指向和重建方向共用事例时间与站址，按无折射的 AltAz 转到 ICRS。缺少站址时仍可写入 UTC。缺少指向时指向坐标为 NaN，未重建的事例仍可保留指向。模拟或缺少时间戳时三列新字段均为 NaN。

时间和指向只描述各事例。计算 TS 图和能谱还需有效观测时间段（GTI）、实际活时间、与重建和切选匹配的仪器响应及背景估计。

## 多台模拟

下面直接使用 LACT_sim 的探测器图像。用原有的清洗配置 `image_cfg` 和重建配置 `reco_cfg`，其中 Hillas 的 `use_fake_hillas` 设为 `False`。如需外部大气模型，在创建处理器前照常加载。这里跳过波形标定器 `Calibrator`。

```python
import json
from pylast.io import LactEventSource, LactDataWriter
from pylast.image import ImageProcessor
from pylast.reco import ShowerProcessor

source = LactEventSource(str(input_root), use_waveforms="timing")
image_processor = ImageProcessor(source.subarray, config_str=json.dumps(image_cfg))
processor = ShowerProcessor(source.subarray, config_str=json.dumps(reco_cfg))

with LactDataWriter(
    source, "output_mc", output_mode="all", write_images=True,
    run_id=20311, subrun_id=1, reco_version="hillas",
) as writer:
    for event in source:
        if event.dl0 is not None and event.dl0.tels:
            image_processor(event)
            processor(event)
        writer(event)
```

使用原生 Hillas 时，如有明确的 ImageQuery，可将处理器的同一份配置块通过 `hillas_config=cfg["HillasReconstructor"]` 传给 writer。原生几何失败时会对相同的图像层重查该选择，区分清洗后有图像和通过重建选择的图像。

使用 `PortableStereoReconstructor` 时可将最后两行换成 `result = stereo(event)` 和 `writer(event, result)`。要保留失败原因、逐镜轴距、E20 能量和 PID23 分数，请传入完整的返回结果。E18 能量只用作 PID23 特征。未提供最终选择规则时 `passed=-1`。同一事件有多个重建方法时可用 `geometry_name`、`energy_name`、`particle_name` 选择。模拟文件不填实测时刻和赤道坐标。缺投放统计时 `mc_n_thrown=-1`，可用已核实的 `metadata` 填入 `mc_n_thrown`、`mc_area` 等信息。不能用触发事件数代替投放数。

## 读出、有效图像和重建状态

- `n_images` 等于该事例的逐镜读出行数，包含有 DL0 但没有有效清洗图像的相机。`n_images_valid` 是其中 `image_valid` 为真的行数。`n_images_used` 是参与方向重建的台数。未执行时可能为 −1。
- 先看 `reco_valid` 和 `reco_reason`，再分别看 `direction_valid`、`energy_valid`、`pid_valid`。有效重建仍可能未通过最终选择。

| reco_status | 含义 |
| --- | --- |
| −1 | 未执行或缺少原因，包括跳过的 LED，见 `reco_reason` |
| 0 | 重建有效 |
| 1 | 无有效图像，或多台重建通过选择的图像不足两张 |
| 2 | 未通过低多重性半径保护 |
| 3 | 几何退化 |
| 4 | 超出模型天顶角范围 |
| 5 | 缺少有效指向 |
| 6 | 有单台图像，未通过模型的图像选择 |

重建器提供的明确原因优先。0803 的 run 20311 和 1115 的 run 1001 生产日志均为 CORSIKA 7.7410，未启用 SLANT，纵向步长 20 g/cm²。`mc_x_max` 取电子与正电子总数峰值所在格的中心，为垂直深度。`x_max` 由估计海拔换算为垂直深度。两者可按垂直深度比较，但应保留真值的分档信息，不额外乘除 cos(20°)。其他模拟批次需先检查其输入约定。

## 读取和关联

### 画相机时间

`tel_id` 直接使用 ROOT 的零起始台号。省略台号时，画出该事例有有效时间的所有读出相机。默认使用清洗前的像素，`cleaned=True` 对两幅图应用相同的 DL1 掩码。灰色表示缺失时间，0 ns 和负时间仍显示颜色。

```python
from pylast.io import LactDataReader
from pylast.visualize import plot_time_images

with LactDataReader("run001001.0001.merged.root") as source:
    event = source.by_id(7303)
    plot_time_images(event, source=source, tel_id=15, show_charge=True)
    plot_time_images(event, source=source, tel_id=15, quantity="mean_time")
    times = source.get_pixel_timing(event)[15]
    print(times["peak_sample"][622], times["peak_time"][622], times["mean_time"][622])
```

对原始 `LactEventSource` 读出的事例也可以调用同一画图函数。合并版或拆分版从文件直接取相对时间。使用拆分版时同时提供 `image_file`。缺少 `time_first_ns` 的旧模拟文件只在 `pixels(i)` 保留原有时间列，不将绝对时间当成相对峰时画出。若实测文件只有采样序号，使用 `quantity="peak_sample"`，纵向色条为从 0 开始的序号。实测时间图只显示电荷大于零的像素，避免未检出脉冲的占位序号 0 被着色。

### 用 LactDataReader 从 DL1 继续处理

从这个版本重新编译并安装 pyLAST，读取需要 `uproot>=5`。原有 `LactEventSource` 读模拟输入，`LactRealEventSource` 读实测输入，`RootEventSource` 仍读原生分层文件。

```python
from pylast.io import LactDataReader
from pylast.visualize import plot_raw_images, plot_clean_images

with LactDataReader("run001001.0001.merged.root") as source:
    event = source.by_id(11507)       # 也可用 source[923] 取第 924 条
    plot_raw_images(event, source=source)
    plot_clean_images(event, source=source)
    events = source.events(["run_id", "event_id", "n_images", "energy"])
    images = source.tel_events(["run_id", "event_id", "tel_id", "intensity", "width"])
```

拆分版以 DL1 为主文件。画相机图时加上 `image_file`，查看已保存的重建时加上 `dl2_file`。下面从实测单台 DL1 重新推理，`mono_config` 沿用本地模型配置。

```python
from pylast.reco.PortableMonoReconstructor import PortableMonoReconstructor

with LactDataReader("dl1/run000444.0001.dl1.root",
                    image_file="dl1_image/run000444.0001.dl1_image.root") as source:
    event = source.by_id(225062)
    mono = PortableMonoReconstructor(source.subarray, mono_config)
    result = mono(event, telescope_id=0)
    plot_clean_images(event, source=source, show_reco_position=True,
                      reconstructor=mono.geometry_name)
```

仅使用多台模型所需的图像参数时，可以直接读 DL1。对于合并版，可以关闭像素和原有重建结果。单台和多台均使用 `use_fake_hillas=False`。

```python
from pylast.reco.PortableStereoReconstructor import PortableStereoReconstructor

with LactDataReader("run001001.0001.merged.root", read_images=False, read_dl2=False) as source:
    stereo = PortableStereoReconstructor(source.subarray, stereo_config)
    result = stereo(source.by_id(11507))
```

- `source.run` 是运行信息字典。`events()` 和 `tel_events()` 返回 DataFrame，省略列名时读全表。精简 user 文件和单独的 DL2 文件只支持表读取。事件对象沿用原生 32 位编号，超出范围请用表读取。
- 同一组拆分文件须匹配 run、分片和格式版本。读取器按事件和台号核对键。无触发事例保留空的 `event.dl1.tels`。清洗失败的相机有电荷时仍在 `event.dl0.tels` 中。
- `source.pixels(i)[tel_id]` 按事例序号读取该镜的电荷、掩码和文件中的时间数组。读回直接使用保存的电荷，不能恢复未保存的波形或重新积分。原生事件角度使用弧度，表格角度使用度。无像素时可以用已保存的 Hillas 参数重建，不能画相机图或重新清洗。
- 原生 Hillas 使用进程共享的大气表。首次访问 `source.subarray` 会选用该文件的高度和深度，缺失时清空旧表。交替使用多个源时，运行原生 Hillas 前调用对应的 `source.activate_atmosphere()`。

### 用 uproot 直接读表

```python
import uproot

with uproot.open(writer.paths["merged"]) as f:
    print(f.keys())
    events = f["events"].arrays(["event_id", "energy", "reco_valid", "passed"], library="np")
    selected = events["passed"] == 1
```

- 单个 writer 对应一个 run 的一个分片。按 `event_id` 严格递增写入，逐镜行按 `tel_id` 排序。默认沿用源文件运行号，如果它为 0 或缺失，应指定唯一的 `run_id`。同一 run 的不同文件应指定不同 `subrun_id`，事件号须在该 run 中唯一。默认禁止覆盖文件。
- `events` 每个事件一行，`tel_events` 和可选的 `pixels` 每个事件每台望远镜一行。按 `(run_id, event_id)` 关联事件，逐镜时再加 `tel_id`。用户版已过滤 LED，不要按行号与完整版拼接。
- `pass_quality`、`pass_gammaness`、`passed` 使用有符号 8 位整数，1 表示通过，0 表示未通过，−1 表示未知或未评估。读取时显式比较 `== 1`。方向、能量和分类的参与台数及逐镜参与标志分别保存。
- 角度单位为度，长度为米，能量为 TeV。`disp` 为沿图像长轴的有符号角位移，`impact` 和 `mc_impact` 为望远镜到簇射轴的垂距。当前 Hillas 和 E20 的 `x_max` 是由海拔换算的垂直大气深度。未提供的可选像素数组为空。
- 文件在 `with` 正常退出或调用 `close()` 后发布。新文件可用 ROOT、uproot 读取。原生 `RootEventSource` 仍使用旧版原生 ROOT 结构。
