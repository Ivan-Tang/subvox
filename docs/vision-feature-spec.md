# Subvox 视觉特征集成规格

> 交给 Codex 实现。请按 P0 → P1 → P2 顺序完成，每个阶段结束后编译并运行测试。

## 1. 目标

给 Subvox 增加**面部唇部视觉特征**，与现有 AirPods 头部运动（IMU）特征融合，提升闭集词表的识别准确率。

核心原则：

- 视觉特征附着在 `MotionSample` 上，尽量少改下游模块；
- 时间对齐放在 `AppModel.ingest`，特征拼接放在 `MotionFeatures.frames`；
- 视觉**不参与**分段（分段继续用 IMU 能量）；
- 不引入第三方依赖，只用 AVFoundation + Vision；
- 保持现有 `@MainActor @Observable`、`Sendable` 风格。

## 2. 非目标

- 不做端到端深度学习/序列模型；
- 不替换 DTW 和 1-NN 分类器；
- 不改 `CaptureController` 的分段算法；
- 常规采集只保存几何特征。实验录制的视频保存选项见 [视觉基线实验](visual-baselines.md)；
- 不处理多张人脸，只取画面中面积最大的人脸。

## 3. 数据流

```
AVCaptureSession (30 fps, 640x480)
  → VNDetectFaceLandmarksRequest
  → VisualSample(t, lipOpen, lipWidth, lipArea, roundness, jawDrop)
  → VisionService.recent 缓冲（最近 2 秒）
                                    │
CMHeadphoneMotionManager (50 Hz)    │
  → MotionSample ──────────────────┴→ AppModel.ingest(sample)
                                        sample.visual = vision.features(at: sample.t)
                                        ↓
                                  CaptureController.ingest（仍用 IMU 能量分段）
                                        ↓ onSegment([enriched MotionSample])
                                  AppModel.handleSegment
                                  ├ Train:  Template（视觉随样本持久化）
                                  └ Decode: TemplateClassifier.predict
                                        ↓
                                  MotionFeatures.frames(set)
                                  视觉 5 维 + IMU 6 维
                                        ↓
                                  DTW → Prediction
```

## 4. 文件级改动

### 4.1 新增 `Subvox/Vision/VisualSample.swift`

```swift
import Foundation

/// 一帧面部唇部几何特征。`t` 与 `MotionSample.t` 使用同一时钟（host time，秒）。
struct VisualSample: Codable, Hashable, Sendable {
    var t: TimeInterval
    var lipOpen: Double      // 上下唇间距 / 脸宽
    var lipWidth: Double     // 左右嘴角间距 / 脸宽
    var lipArea: Double      // 唇部多边形面积 / 脸宽²
    var roundness: Double    // lipWidth / max(lipOpen, epsilon)，圆唇度
    var jawDrop: Double      // 下巴点相对鼻尖的垂直位移 / 脸宽
}
```

### 4.2 新增 `Subvox/Vision/VisionService.swift`

职责：

- 用 `AVCaptureSession` 采集前置摄像头（640×480，30 fps）；
- 每帧跑 `VNDetectFaceLandmarksRequest`；
- 提取 outer lips / inner lips / 下巴点 / 鼻尖点；
- 计算 5 个归一化特征；
- 维护最近 2 秒的 `VisualSample` 缓冲；
- 提供按时间插值的 `features(at:)`。

建议接口：

```swift
@MainActor @Observable
final class VisionService {
    private(set) var isRunning = false
    private(set) var error: String?
    private(set) var latest: VisualSample?
    private(set) var faceDetected = false

    /// 最近 2 秒的视觉特征，按 t 升序。
    @ObservationIgnored private var recent: [VisualSample] = []

    func start() async
    func stop()
    func toggle() async

    /// 返回 t 时刻的插值特征；缓冲为空或超出范围时返回 nil。
    func features(at t: TimeInterval) -> VisualSample?
}
```

实现要点：

1. **权限**：`AVCaptureDevice.requestAccess(for: .video)`，拒绝时设置中文错误文案。
2. **设备**：`AVCaptureDevice.default(for: .video)`，配置 `activeVideoMinFrameDuration` 为 1/30。
3. **输出**：`AVCaptureVideoDataOutput`，`alwaysDiscardsLateVideoFrames = true`。
4. **线程**：采集回调在专用队列；Vision 在回调队列内同步执行；结果通过 `Task { @MainActor in ... }` 追加到 `recent`。
5. **时间戳**：用 `CMSampleBufferGetPresentationTimeStamp(buffer)` 转 `CMTimeGetSeconds`，**不要用当前时间**。若与 `MotionSample.t` 基准不一致，用 `CMClockGetHostTimeClock()` 做转换，并在首次采集时记录偏移。
6. **缓冲裁剪**：只保留 `t >= now - 2` 的样本。
7. **插值**：`features(at:)` 找 `t` 前后两个样本做线性插值；`t` 早于第一个或晚于最后一个超过 100 ms 时返回 nil。
8. **人脸选择**：按 bounding box 面积取最大的一张。
9. **特征计算**：
   - 脸宽 = 左右脸颊关键点距离（或 bounding box 宽度）；
   - lipOpen = 上下唇中点垂直距离 / 脸宽；
   - lipWidth = 左右嘴角距离 / 脸宽；
   - lipArea = outer lips 多边形面积（shoelace）/ 脸宽²；
   - roundness = lipWidth / max(lipOpen, 1e-3)；
   - jawDrop = 下巴点 y 与鼻尖点 y 的差 / 脸宽。
   - Vision 的归一化坐标原点在左下，注意 y 轴方向。
10. **失败容忍**：某帧没有脸或关键点不全时跳过，不报错、不中断。

### 4.3 修改 `Subvox/Motion/MotionSample.swift`

增加可选视觉字段：

```swift
/// 视觉特征；摄像头未开启或该帧无脸时为 nil。
var visual: VisualSample? = nil
```

要求：

- `init(_ m: CMDeviceMotion)` 不设置该字段；
- 保持 `Codable` 合成，确保旧 `dataset.json`（没有 visual 字段）仍能解码；
- 测试旧数据加载：`TemplateStore.load()` 不崩溃。

修改 `csvRow` 和 `csvHeader`：

```
...,qw,qx,qy,qz,lip_open,lip_width,lip_area,roundness,jaw_drop
```

视觉为 nil 时写空字段或 `nan`，任选一种，但需在文件头注释说明。

### 4.4 修改 `Subvox/App/AppModel.swift`

- 增加 `let vision = VisionService()`；
- `start()` 中绑定/启动（摄像头默认**关闭**，由用户手动开启）；
- `ingest(_ sample:)` 中做时间对齐：

```swift
private func ingest(_ sample: MotionSample) {
    var enriched = sample
    if vision.isRunning {
        enriched.visual = vision.features(at: sample.t)
    }
    capture.ingest(enriched)
    recorder.record(enriched)
}
```

- 不改 `handleSegment` 的类型签名。

### 4.5 修改 `Subvox/Decoding/MotionFeatures.swift`

`FeatureSet` 增加：

```swift
static let visual = FeatureSet(rawValue: 1 << 3)
```

**`all` 保持不变**（只含 acceleration/rotation/attitude），避免未开摄像头时全 0 通道污染特征。

`frames(_:set:)` 增加视觉通道：

```swift
let includeVisual = set.contains(.visual)
    && samples.allSatisfy { $0.visual != nil }

// 每帧
if includeVisual, let v = s.visual {
    values += [v.lipOpen, v.lipWidth, v.lipArea, v.roundness, v.jawDrop]
}
```

注意：只有整段都带视觉时才加通道，否则维度不一致会让 DTW 崩溃。全段无视觉时静默回退到纯 IMU。

### 4.6 不需要改的模块

- `CaptureController`：分段仍用 IMU 能量；
- `Template` / `TemplateStore`：`MotionSample` 是 Codable，视觉自动持久化；
- `TemplateClassifier` / `Evaluation`：DTW 自动适配多通道；
- `DTW`：不改。

### 4.7 修改 UI

- `Views/SensorsView.swift`：新增 `VisionCard`，包含摄像头开关、错误文案、是否检测到人脸、5 个特征的实时数值（可选：一个简单预览）。
- `Views/TrainView.swift` 和 `Views/DecodeView.swift`：`FeatureToggle` 增加一项 `FeatureToggle(title: "Vision", option: .visual)`。
- 视觉开关与摄像头状态联动：摄像头未运行时，视觉开关置灰或提示“请先在 Sensors 页开启摄像头”。

### 4.8 权限配置

在 `project.yml` 的 `info.properties` 和 `Subvox/Info.plist` 中增加：

```xml
<key>NSCameraUsageDescription</key>
<string>Subvox 使用摄像头提取唇部几何特征，与头部运动数据融合，用于无声口型识别研究。画面在本机处理。仅在你启用实验视频录制时保存到本机。</string>
```

## 5. 分阶段任务

### P0：采集与可视化（不改分类器）

1. 新增 `VisualSample`、`VisionService`；
2. Sensors 页加 `VisionCard`（开关、状态、5 个实时特征）；
3. 加摄像头权限；
4. 验收：打开摄像头，默念时 5 个特征数值随嘴部动作变化；关闭摄像头后无崩溃。

### P1：特征融合

1. `MotionSample.visual`；
2. `AppModel.ingest` 时间对齐；
3. `FeatureSet.visual` + `MotionFeatures.frames` 拼接；
4. Train/Decode 增加 Vision 开关；
5. 验收：
   - 旧 `dataset.json` 可加载；
   - 摄像头开启时录制模板，`Template.samples[*].visual != nil`；
   - 关闭摄像头时 Evaluate 仍按纯 IMU 工作；
   - `xcodebuild test` 全部通过。

### P1.1：修复混合模板的维度一致性（重要）

问题：旧模板没有 `visual` 字段，新模板有。当 `featureSet` 含 `.visual` 时，`TemplateClassifier` 和 `Evaluation` 会得到 6 维和 11 维混合序列；`channelScales` 以第一个序列的维度为准，`DTW` 又按较短维度比较，导致视觉通道被**静默忽略**。

要求：

1. `TemplateClassifier.init?(templates:featureSet:)`：当 `featureSet.contains(.visual)` 时，只使用满足 `samples.allSatisfy { $0.visual != nil }` 的模板；过滤后标签数不足 2 时返回 nil。
2. `Evaluation.run`：同样过滤；过滤后不满足“≥2 词、每词 ≥2 条”时返回 nil。
3. 增加测试：
   - 混合 2 个无视觉模板 + 2 个有视觉模板，`featureSet` 含 `.visual` 时，分类器只使用有视觉的模板；
   - 只有旧模板时，视觉分类器返回 nil；
   - 纯 IMU 分类器仍能使用旧模板。
4. 如果分类器因过滤为 nil，Train/Decode 的提示文案要说明“视觉模式只使用开启摄像头后录制的样本”。

### P1.2：容忍少量视觉丢帧（重要）

实际录制发现：嘴唇闭合（如“是”）时 `innerLips` 容易检测失败，或录制开头视觉缓冲未就绪，导致模板中少量帧没有 `visual`，被 `allSatisfy` 整段排除。

要求：

1. `VisionService.measure`：`innerLips` 缺失时，用 `outerLips` 的上下唇中点距离近似 `lipOpen`；只有 `outerLips` 或面部轮廓缺失时才丢弃该帧。
2. `VisionService.features(at:)`：端点保持容差从 100 ms 放宽到 250 ms。
3. `MotionFeatures.frames`：视觉模式下，对缺失 `visual` 的样本做前向/后向填充（使用最近的有效视觉值），保证所有帧维度一致；不要用 0 填充。
4. `TemplateClassifier` / `Evaluation` 的视觉过滤条件：从 `allSatisfy { visual != nil }` 改为“模板中至少 70% 的样本有原始 visual”。
5. 增加测试：
   - 一个模板 10 帧中 8 帧有视觉，视觉模式下仍可使用；
   - 只有 50% 帧有视觉的模板被排除；
   - 填充后所有帧维度一致。

### P3：视觉实时可视化

目标：在 Sensors 页实时显示面部/嘴部关键点和 5 条视觉特征曲线，风格与现有 IMU `SignalPlot` 一致。

要求：

1. 新增 `NormalizedPoint`（`x`、`y`，`Sendable`、`Hashable`）和 `FaceLandmarks`（`t`、`outerLips`、`innerLips`、`faceContour`、`nose`，均为 `[NormalizedPoint]`）。
2. `VisionService` 增加：
   - `private(set) var latestLandmarks: FaceLandmarks?`，只保留最新一帧，不持久化；
   - `private(set) var history: [VisualSample]`，最近 8 秒，参与 `@Observable`，用于绘制曲线；
   - 关闭摄像头时清空两者。
3. `LipCamera` 的回调改为同时返回 `VisualSample?` 和 `FaceLandmarks?`；`measure` 保留当前已提取的关键点，不要为了预览额外增加检测成本。
4. Sensors 页 `VisionCard` 增加：
   - `FacePreviewView`：用 `Canvas` 绘制外唇、内唇轮廓（闭合多边形），以及面部轮廓、下巴、鼻尖点；Vision 归一化坐标 y 向上，绘制时注意翻转；
   - `VisualPlot`：5 条曲线（lipOpen、lipWidth、lipArea、roundness、jawDrop），最近 8 秒，配色与现有 `SignalPlot` 风格一致；
   - 摄像头关闭或无脸时显示占位文案，不崩溃。
5. 隐私：关键点只在内存中用于绘制，不写入 `dataset.json`、`motion.csv` 或任何 session 文件。
6. 不要修改 `MotionSample`、`MotionFeatures`、`TemplateClassifier`、`DTW`、`CaptureController`。
7. 验收：开启摄像头后，预览轮廓随嘴部动作变化；5 条曲线持续滚动；关闭摄像头后预览和曲线清空；构建和测试通过。

### P3.1：视觉信号平滑（去抖）

问题：逐帧 Vision 关键点和 5 个特征存在高频抖动，实时预览和曲线明显不稳。

要求：

1. 新增 `OneEuroFilter`（时间域低通，自适应截止频率），参数建议 `minCutoff = 1.0`、`beta = 0.5`、`dCutoff = 1.0`；也可先做 3 点中值滤波再去抖。
2. 对 `FaceLandmarks` 的每个关键点坐标按索引分别滤波；对 `VisualSample` 的 5 个标量分别滤波。关键点数量变化时重置该区域的滤波状态。
3. 滤波在 `LipCamera` 的串行队列内、`receive` 之前完成，保证线程安全。
4. **显示和采集使用同一份滤波后的值**：`VisualSample` 进入 `history`、`latest`、`dataset.json` 和 `motion.csv` 的都是平滑值，避免训练数据与预览不一致。
5. 摄像头启动/停止时重置所有滤波器，避免跨会话污染。
6. 不改变 `VisualSample` / `FaceLandmarks` 的结构和 CSV 列。
7. 增加测试：对含高频噪声的常量序列滤波后，尾部方差显著下降；`reset()` 后输出从新状态开始；快速阶跃输入仍能在一个合理时间内跟上（不过度延迟）。
8. 验收：Sensors 页预览轮廓和 5 条曲线明显更稳；快速张嘴时仍能跟上。

### P2：录制与文档

1. `SessionRecorder` 的 CSV 增加视觉列；
2. 在 README 或 `docs/` 下补充使用说明（如何开启摄像头、如何解读 Vision 开关）；
3. 验收：录制一个 session，`motion.csv` 有 5 个视觉列且与 IMU 时间对齐。

## 6. 验收命令

```sh
cd /Users/IvanTang/subvox-zh
xcodegen generate
xcodebuild -project Subvox.xcodeproj -scheme Subvox \
  -destination 'platform=macOS' -derivedDataPath build \
  CODE_SIGNING_ALLOWED=NO build
xcodebuild -project Subvox.xcodeproj -scheme Subvox \
  -destination 'platform=macOS' -derivedDataPath build \
  CODE_SIGNING_ALLOWED=NO test
```

手动验证：

1. 启动 app，进入 Sensors，开启摄像头；
2. 正对屏幕，默念“大 / 妈 / 四 / 十”，观察 5 个特征变化；
3. 录制几组模板，切到 Train，确认 Vision 特征可开关；
4. 关闭摄像头，确认 app 不崩溃且 Evaluate 正常。

## 7. 约束与注意事项

- 不要修改 `DTW.swift` 的距离公式；
- 不要让视觉参与 `CaptureController` 的触发/分段；
- 不要把 `.visual` 放进 `FeatureSet.all`；
- 不要用处理完成时间做时间戳，必须用 sample buffer 的 presentation time；
- 不要引入 SwiftPM 依赖；
- 所有新增类型尽量 `Sendable`，UI 更新回 `@MainActor`；
- 错误文案用中文，与现有 `AudioService`/`MicTranscriber` 风格一致；
- 旧数据集和新数据必须能共存（视觉字段 optional）。

## 8. 已知的预期结果

- 视觉能改善：大/妈、打开/报告、不是/停、下一个/返回；
- 视觉**不能**区分：四/十（舌位不可见）、妈/骂（声调不可见）；
- 因此整体准确率会提升，但这两对仍是上限；不要为了让这两对分开而引入语言模型（后续单独任务）。
