# LACT_sim 数据字段、pyLAST 层级与画图

本文说明 LACT_sim 的相机输出怎样进入 pyLAST，以及画图时实际使用的是哪一层数据。

## 1. 探测器处理顺序

当前电子学主链为：

```text
Cherenkov p.e. + NSB p.e.
          |
          v
饱和前总输入（primary p.e.）
          |
          v
SiPM 微单元饱和
          |
          v
最终积分图像（fired p.e.）
          |
          v
ROOT observations.image_pe
          |                         |
          | 无波形或跳过波形        | 读取 mV 波形
          v                         v
pyLAST event.dl0              ROOT waveforms.sample_value
                                    |
                                    v
                              LactEventSource mV→PE
                                    |
                                    v
                              pyLAST R1 (PE charge/bin)
                                    |
                                    v
                              原版 Calibrator -> DL0 (PE)
```

Cherenkov 真值同时走一条独立的诊断路径：

```text
饱和前 Cherenkov p.e.（不含 NSB）
          |
          v
ROOT observations.image_primary_cherenkov_pe
          |
          v
pyLAST event.simulation.tels[tel_id].true_image
```

因此，`image_pe - image_cherenkov_pe` 不能简单解释为 NSB。`image_pe`
还经过了非线性的 SiPM 饱和；只有在关闭饱和时，这个差值才可直接对应加入的
NSB。

## 2. 字段与数据层级对应

| 文件字段 | 含义 | pyLAST 对应 | 推荐用途 |
| --- | --- | --- | --- |
| ROOT `observations.image_pe` | 包含上游已模拟的 SiPM 响应的积分电荷 | `event.simulation.tels[tel_id].detector_image_pe`，无波形或设置 `use_waveforms=False`、`"timing"` 时也写入触发镜 DL0 | 默认模拟相机图和阈值标记 |
| ROOT `observations.image_primary_cherenkov_pe` | PDE 后、饱和前的 Cherenkov 真值，不含 NSB | `event.simulation.tels[tel_id].true_image` | 真值诊断；旧文件的 `image_cherenkov_pe` 仍可读取 |
| ROOT `observations.image_primary_nsb_pe` | 饱和前 NSB 分量 | 当前不映射到标准 pyLAST 层级 | NSB 分量诊断 |
| ROOT `observations.image_fired_cherenkov_pe` | 微单元饱和后的 Cherenkov 整数 fired PE | 当前不映射到标准 pyLAST 层级 | 饱和诊断 |
| ROOT `waveforms.sample_value` | 4 ns 平均电压，单位由 `waveform_config.sample_unit` 指明 | `event.r1.tels[tel_id].waveform` | 触发、时间分析和后续 DL0 提取 |
| ROOT `fired_pe_hits.charge_factor` | 每次雪崩抽到的实测相对电荷 | 当前不映射到标准 pyLAST 层级 | 波形电荷闭合诊断 |
| HDF5 `/images/dense/pe` | 经过 SiPM 饱和的最终积分图像 | `LactEventSource` 不直接读取 HDF5 | HDF5 直接诊断 |
| HDF5 `/images/dense/primary_cherenkov_pe`、`primary_nsb_pe` | 饱和前分量 | `LactEventSource` 不直接读取 HDF5 | 分量诊断 |
| HDF5 `/images/dense/fired_cherenkov_pe`、`fired_nsb_pe` | 饱和后分量 | `LactEventSource` 不直接读取 HDF5 | 饱和诊断 |
| HDF5 `/waveforms/samples.sample_value` | 与 ROOT/CSV 相同的稀疏 4 ns mV 样本 | `LactEventSource` 不直接读取 HDF5 | 波形积分与格式复核 |

这里的“真值”必须区分：

- ROOT `image_primary_cherenkov_pe` 是 **Cherenkov-only truth**；
- HDF5 的 primary Cherenkov 与 primary NSB 分量之和是 **饱和前总输入**。

两者在启用 NSB 时不是同一个量。

## 3. 无波形和有波形的区别

1115 ROOT 样例使用 `use_waveforms="timing"`，从 `observations.image_pe` 构建触发镜 DL0，
另从 R1 波形计算峰时、峰值采样点和全窗口正振幅加权均时。写入 ROOT 和画时间图都使用同一时间轴。
若不需要波形，设置 `use_waveforms=False` 可跳过读取。没有波形树的输入直接用 LACT_sim
保存的峰时。以上情况均跳过 `Calibrator`，详见[相机时间](lact_output_zh.md#相机时间)。

```python
from pylast.io import LactEventSource

source = LactEventSource("lact_events.root", use_waveforms="timing")
event = next(e for e in source if e.dl0 is not None and e.dl0.tels)
tel_id = min(event.dl0.tels)

image = event.dl0.tels[tel_id].image
truth = event.simulation.tels[tel_id].true_image
```

原先的波形分析脚本可以继续使用默认的 `use_waveforms=True`。如果存在波形树且
`waveforms.sample_value` 单位为 mV，读取时先换算成每个采样点的 PE 电荷并建立 R1。
再由 `Calibrator` 生成 DL0。全波形积分的计算方式如下。

```text
PE = sum_t(sample_value_mV) * sample_width_ns / single_pe_area_mv_ns
```

需要对保存的采样窗口积分时，使用全波形提取器。积分结果可能与模拟直接输出的
`image_pe` 不同。

```python
import json
from pylast.calib import Calibrator

source = LactEventSource("lact_events.root", use_waveforms=True)
event = next(e for e in source if e.r1 is not None and e.r1.tels)
tel_id = min(event.r1.tels)
calibrator = Calibrator(
    source.subarray,
    json.dumps({"image_extractor_type": "FullWaveFormExtractor"}),
)
calibrator(event)
image = event.dl0.tels[tel_id].image
```

因此 `FullWaveFormExtractor` 直接求和 R1 即得到 PE；原有 `Calibrator`、
`ImageExtractor`、`ImageProcessor` 和 `CameraReadout` 的处理逻辑无需了解 LACT 的
mV 单位或定标常数。`LocalPeakExtractor` 默认积分峰附近 7 个 time bin；当
`apply_correction=true` 时，它使用 ROOT 内文件级实测参考脉冲计算窗口包含比例
并修正尾部。旧的 PE-proxy 文件保持比例 1，不做额外定标。

### 饱和标记

模拟默认在读入时按 `observations.image_pe >= 10000` 标记像素。示例显式设为 7000 PE，以模拟传输可恢复上限。SiPM 非线性已由模拟处理。
所有已保存的相机都带有标记，包括未触发镜。后续加噪、清图不改变标记，也不覆盖探测器响应或模拟真值。

```python
source = LactEventSource("lact_events.root", saturation_threshold_pe=7000)
event = source[0]
camera = event.simulation.tels[tel_id]
pixels = camera.saturation_mask
flag = camera.is_saturated
count = camera.n_saturated_pixels
threshold = camera.saturation_threshold_pe
```

`saturation_mask` 和原图像素顺序一致，至少一个像素标记为真时 `is_saturated` 为真。
这四个字段随读出传入 R1、DL0、DL1。默认仅标记。需要在重建中使用标记时，可以在原有 `ImageProcessor` 配置中添加以下选项。

| 选项 | 默认值 | 行为 |
|---|---|---|
| `cap_saturated_pixels` | `false` | 启用后，在计算清图和图像参数时，将标记像素的分析值替换为设定阈值。模拟的 `fake_image` 在触发计算和减背景之后替换。DL0、DL1 的 `image` 仍保存原始电荷。 |
| `exclude_saturated_pixels_at` | `0` | 正整数表示饱和像素数量达到该值即跳过本镜的 DL1、模拟清图和 Hillas 计算。0 关闭剔除。例如设为 3 时，含 1 或 2 个饱和像素的镜仍参与处理。保留触发列表、原始信号和同事例其他镜。 |

对同一个事例再次运行 `ImageProcessor` 时，已有的 DL1 相机会被替换或移除。需要比较两次结果时，请先复制要保留的数组和数值，处理完成后再从 `event.dl1.tels` 获取相机。

[实测读出](real_data.md#硬件饱和标记)按所选增益使用硬件标记。未提供标记时四个字段均为 `None`。已提供硬件标记时没有数值阈值，`cap_saturated_pixels` 不替换电荷，按计数剔除仍可用。

## 4. 画图层级

LACT 相机总览默认使用 `auto`，优先显示 `observations.image_pe`，没有模拟响应图时回退至 DL0。

```python
from pylast.visualize import plot_event_quicklook

result = plot_event_quicklook(
    "lact_events.root",
    output_dir="plots",
    event_index=0,
    image_level="auto",
)
```

直接使用 `EventVisualizer` 时也建议显式写出层级：

```python
from pylast.visualize import EventVisualizer

visualizer = EventVisualizer(source)

# LACT_sim 输出的积分电荷
visualizer.plot_event(event, image_level="detector")

# 单独查看响应前的切伦科夫真值，旧名 simulation 仍可使用
visualizer.plot_event(event, image_level="truth")
```

相机图可以同时叠加真实方向点和真实 shower-detector plane（SDP）：

```python
from pylast.visualize import plot_clean_images

plot_clean_images(
    event,
    visualizer=visualizer,
    ideal=True,             # 兼容入口：同时显示真实方向点和真实 SDP
    show_truth_sdp=True,    # 也可单独控制真实 SDP
    reco=True,
)
```

其中洋红 `×` 是 MC 真实方向，洋红实线是由 MC `alt/az`、真实 core 和望远镜
位置构造的真实 SDP 投影；红色椭圆/虚线是 Hillas，蓝色 `+`/虚线是重建
方向/重建 SDP。若输入没有有限的真实 core（例如部分最小 Photon CSV），真实
SDP 线会自动省略，但真实方向点仍可显示。

不要依赖通用绘图函数的默认值。pyLAST 同时服务于 LACT ROOT、simtelarray
等输入，不同接口的历史默认层级可能不同；显式指定 `image_level` 最安全。

## 5. NSB 应该在哪里加入

### 推荐：在 LACT_sim 中加入

生产模拟应在 LACT_sim 中启用 NSB。这样处理顺序是：

```text
Cherenkov + NSB -> SiPM 饱和 -> 触发 -> image_pe -> pyLAST DL0
```

pyLAST 读取 DL0 后不应再次加入 NSB，否则会重复计数。

### pyLAST 现有的近似

对未加入夜天光的 LACT 模拟，可用 `image_processor.poisson_noise` 在
`detector_image_pe` 上添加 Poisson 噪声，重算触发并扣除背景均值。
结果保存在 `fake_image`，不再做 8,000 PE 截断。没有探测器积分图的其他模拟源
沿用切伦科夫真值作为输入。这种近似忽略了夜天光与信号对微单元的竞争。
已在 LACT_sim 加入夜天光时应将该参数设为零。

若以后要在 pyLAST 内实现等价的探测器级 NSB，至少需要饱和前
`primary_pe`（或逐 p.e. 到达时间/波形）、NSB 率和积分窗，并重新执行饱和与
触发。对当前无波形 ROOT，只有 `image_pe` 和 Cherenkov-only 真值，信息不足以
严格反演并重做这条链。
