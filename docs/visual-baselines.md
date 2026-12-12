# 中文无声口型的纯视觉基线

公开数据上的模型实测与统一指标见 [Chinese-LiPS 纯视觉基准](chinese-lips-benchmark.md)。

用同一组人工标注的口型片段比较纯视觉和视觉加 AirPods IMU。按完整录制会话划分训练、调参和测试。同一模型架构做融合对照时，固定视觉编码器、片段和测试集，再增添 IMU 分支。

## 模型候选

| 方案 | 输入与输出 | 实验角色 |
| --- | --- | --- |
| Apple Vision 五维特征 + DTW | 五维时序 → 指令 | 已实现的轻量基线。可以用既有模板回放。 |
| MediaPipe Face Landmarker + DTW 或线性分类头 | 视频 → 3D 嘴部关键点或 blendshape 时序 → 指令 | 几何特征基线。可以保留完整嘴部形变，用本地会话训练。 [模型](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) |
| LRW-1000 DenseNet3D / Learn an Effective Lip Reading Model without Pains | 嘴部帧序列 → 固定词表分数 | 冻结视觉编码器并训练本项目的指令分类头。原分类头的词表由 LRW-1000 决定。 [DenseNet3D](https://github.com/VIPL-Audio-Visual-Speech-Understanding/LRW1000--CAS-VSR-W1k) · [词级模型与权重](https://github.com/VIPL-Audio-Visual-Speech-Understanding/learn-an-effective-lip-reading-model-without-pains) |
| AV-LLM/AVSR CMLR | 视频 → 中文转写 | 优先跑的零样本中文对照。官方配置为 25 fps，可切换 CPU。MediaPipe 预处理入口使用旧版 `mp.solutions` 接口，配置环境时需验证版本兼容性。 [模型库](https://github.com/AV-LLM/AVSR#model-zoo) · [推理入口](https://github.com/AV-LLM/AVSR/blob/master/infer.py) |
| CNVSRC 2025 官方纯视觉基线 | 裁好的嘴部视频 → 中文转写 | 第二个中文对照。官方发布独立预训练和微调权重，可用于零样本转写或提取表征。 [基线代码](https://github.com/liu12366262626/CNVSRC2025/tree/main/VSR) · [权重](https://huggingface.co/ReflectionL/CNVSRC2025Baseline) |
| ViSpeR VSR | 嘴部视频 → 中文或其他语言转写 | 多语视觉对照。选择 `visper_vsr_base.pth` 和 `data.modality=video`。 [推理说明](https://github.com/YasserdahouML/visper#evaluation) · [纯视觉权重](https://huggingface.co/tiiuae/visper/blob/main/visper_vsr_base.pth) |
| AV-HuBERT | 嘴部帧序列 → 视觉表征 → 本地指令 | 通用预训练表征对照。测试时仅输入视频，用训练会话拟合相同大小的指令分类头。 [官方权重及纯视觉模式](https://github.com/facebookresearch/av_hubert) |

不同项目公布的分数来自各自的数据集。Subvox 的模型比较以同一批自录测试片段计算。

在 AISHELL6-Whisper 的两段 96×96 网页样片上，本机 MediaPipe 检出人脸关键点的帧数为正常发声 81/127、耳语 58/112。Apple Vision 在相同样片上成功提取五维值的帧数分别为 119/127、80/112。这是两段低分辨率样片的回放检查，尚未比较两套关键点对指令分类的影响。 [公开样片](https://zutm.github.io/AISHELL6-Whisper/#demo-samples)

## 已有模板的离线回放

本机已有 8 个词、每词 10 条、共 80 条五维视觉和 IMU 模板。每词最晚两条留作测试，共 64 条训练、16 条测试。三个方案均使用完整的人工录制片段，缩放仅使用训练样本。旧数据没有视频或会话编号，因而这组结果只反映按词的时间留出。

| 特征 | Top-1 正确 | 默认阈值接受 | 接受且正确 |
| --- | ---: | ---: | ---: |
| 纯视觉五维 | 11 / 16 | 13 / 16 | 10 / 16 |
| 纯 IMU | 9 / 16 | 11 / 16 | 7 / 16 |
| 五维视觉 + IMU | 15 / 16 | 11 / 16 | 10 / 16 |

```sh
mkdir -p build
swiftc -O Subvox/Decoding/{DTW,MotionFeatures,TemplateClassifier,TemplateStore}.swift \
  Subvox/Motion/MotionSample.swift Subvox/Vision/VisualSample.swift \
  experiments/TemplateBaseline.swift -o build/template-baseline
build/template-baseline "$HOME/Library/Application Support/Subvox/dataset.json"
```

## 录制和导出自有视频

连接 AirPods，打开 Sensors 的摄像头，勾选 **Save camera video locally**。回到 **Train**，从工具栏开始录制。在每次按住空格前选好命令词，录完后从工具栏停止。每个会话重复相同词表，跨会话重新戴耳机并保持相同的无声口型指令。至少录制两个会话以便分开训练和测试，需要调阈值时另录调参会话。

每个目录包含 `video.mov`、`motion.csv`、`events.csv`、`meta.json`。长视频使用 H.264 并保留采集时序，视频文件没有麦克风音轨。对于会话时间 `t`，对应的视频时间是 `t - videoStartOffsetSeconds`。`motion.csv` 和 `events.csv` 使用同一个会话时间原点。

导出脚本使用 Train 页的真值标签。带 `--mouth-model` 时，先在整段会话上跟踪面部关键点，根据眼角校正旋转、缩放和平移，再平滑嘴部中心并裁成 **96×96、25 fps、无音轨 MP4**。省略该选项会导出原视野的片段。纯视觉模型运行时只读取口部 MP4，融合实验仍通过清单中的会话路径和标注区间读取同一段 IMU。

先准备可运行的 FFmpeg 和 [MediaPipe Face Landmarker 模型文件](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task)。用 `uv` 启动导出可在隔离的 Python 环境中加载 MediaPipe 和 OpenCV。

```sh
uv run --no-project --python 3.12 --with mediapipe --with opencv-python \
  python experiments/video_baseline.py export \
  --train /path/to/train-session --test /path/to/test-session \
  --mouth-model /path/to/face_landmarker.task --output build/visual-benchmark
python3 experiments/video_baseline.py score \
  build/visual-benchmark/manifest.csv /path/to/predictions.csv
```

可用 `--ffmpeg /path/to/ffmpeg` 指定二进制。如果系统的 FFmpeg 无法运行，可以用 `uv run --no-project --python 3.12 --with imageio-ffmpeg python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'` 找到独立的 FFmpeg。本机模型文件已准备在 `build/models/face_landmarker.task`。处理单段视频可用相同的 Python 环境运行 `python experiments/mouth_crop.py INPUT.mp4 OUTPUT.mp4 --model build/models/face_landmarker.task`。

口部清单保留人工标注的 `start` 和 `end`，并额外记录 `clip_first_frame_session_time`，用于把裁剪片段第 0 帧映射回会话时间。连续缺点不超过 5 帧时进行插值或沿用端点，更长的空窗保留黑帧，维持视频和 IMU 的时间轴。清单分别记录实测、插值和缺失帧数。

结果 CSV 的每行是 `id,prediction`。空文本或缺少该片段的预测计作未接受和错误。评分同时给出指令精确匹配率、接受率、接受后准确率和 CER。对零样本文字输出采用统一的 Unicode 归一化，并去掉空格和标点。需要闭集指令映射时，在测试前固定映射规则或只用训练会话拟合。
