# LACT 的 DL1、DL2 输出

在原有清洗和重建循环里调用 `LactDataWriter`。它直接写出 ROOT TTree，使用时需要当前 Python 环境能 `import ROOT`。原有 `DataWriter`、`RootEventSource` 和 FITS 导出接口保持原样。

| output_mode | 输出内容 |
| --- | --- |
| `"split"`（默认） | 分开写入 `dl1/`、`dl2/<reco_version>/` 和可选的 `dl1_image/` |
| `"merged"` | 在 `merged/<reco_version>/` 写一个完整文件，合并所有拆分版分支 |
| `"user"` | 在 `user/<reco_version>/` 写一个精简文件，去掉 LED 事件，保留未通过科学选择的事件 |
| `"all"` | 在同一次循环中生成以上三种输出 |

四种模式都支持 `write_images=False`，此时跳过像素数组和 `dl1_image` 文件，保留图像参数。仅写 `merged` 时也可保留全部像素。

## v0.3 运行与模拟信息

`run.format_version` 表示文件格式，`reco_version` 表示重建版本。v0.3 移除 `software` 和 `software_commit`。需要追踪 pyLAST 版本时，可在该批生产记录中保存 Git 提交号。保留像素的完整文件含 154 个独立分支。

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
from pylast.io import LactDataWriter
from pathlib import Path

# calibration_file 与创建 LactRealCalibrator 时传入的 LED 文件一致。
metadata = dict(
    calib_version=Path(calibration_file).name,
    cut_version=f"{mono.runtime.manifest['candidate_id']}/{mono.group}/{mono.branch}",
)

with LactDataWriter(
    source, "output", output_mode="merged", write_images=True,
    run_id=444, subrun_id=1, reco_version="mono_v3", metadata=metadata,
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

- 需要 RA、Dec 时给构造函数传入 `location`（Astropy 的 `EarthLocation`）。采用近似站址时另传 `metadata={"site_approximate": True}`。缺站址或缺事件时间时坐标留为 NaN。
- 实测 `time_ns` 为 TAI 纳秒整数，保留 8 ns 的 Rabbit 时钟精度。`time` 是相对 `run.mjd_ref` 的 TAI 秒。分片跨天时可通过 `metadata={"mjd_ref": ...}` 指定统一零点。
- `peak_sample` 取所选增益的采样点序号。eventShow 无 R1 时用 DL0 电荷与两路 C1 标定结果逐像素精确匹配。两路无法区分且峰位不同时该像素写 NaN。缺采样周期时不要由序号推算 `peak_time`。

## 多台模拟

沿用模拟事件源、图像处理器和 C++ 多台 `ShowerProcessor`。如果模拟输入还需要标定，先运行原有标定步骤。

```python
with LactDataWriter(
    source, "output_mc", output_mode="all", write_images=False,
    run_id=20311, subrun_id=1, reco_version="hillas",
) as writer:
    for event in source:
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
