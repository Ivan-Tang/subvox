import CoreAudio
import SwiftUI

struct SensorsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let motion = model.motion
        let span = motion.latest.map { ($0.t - 8)...$0.t }

        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .top, spacing: 16) {
                    motionCard
                    MicrophoneCard()
                }

                VisionCard(vision: model.vision)

                GroupBox("Live motion (last 8 s)") {
                    VStack(spacing: 12) {
                        SignalPlot(title: "User acceleration (g)", samples: motion.history,
                                   channels: SignalPlot.acceleration, span: span, minScale: 0.01)
                        SignalPlot(title: "Rotation rate (rad/s)", samples: motion.history,
                                   channels: SignalPlot.rotation, span: span, minScale: 0.05)
                        SignalPlot(title: "Attitude (rad)", samples: motion.history,
                                   channels: SignalPlot.attitude, span: span, minScale: 0.1)
                    }
                    .padding(6)
                }

                RecordingCard()
            }
            .padding(20)
        }
    }

    private var motionCard: some View {
        let motion = model.motion
        return GroupBox("AirPods motion") {
            VStack(alignment: .leading, spacing: 8) {
                LabeledContent("Status", value: motion.status.label)
                LabeledContent("Sample rate", value: String(format: "%.1f Hz", motion.sampleRate))
                LabeledContent("Samples", value: "\(motion.sampleCount)")
                if let s = motion.latest {
                    LabeledContent("Gravity", value: String(format: "%.2f, %.2f, %.2f", s.gx, s.gy, s.gz))
                }
                if motion.status == .waiting {
                    Text("Put in AirPods Pro and make sure they're the active output on this Mac.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .font(.callout.monospacedDigit())
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(6)
        }
    }
}

private struct VisionCard: View {
    @Environment(AppModel.self) private var model
    let vision: VisionService

    private var status: String {
        if vision.isStarting { return "Starting camera…" }
        if !vision.isRunning { return "Camera off" }
        return vision.faceDetected ? "Face detected" : "No face detected"
    }

    var body: some View {
        GroupBox("Vision") {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Button(vision.isRunning ? "Stop Camera" : "Start Camera") {
                        Task { await vision.toggle() }
                    }
                    .disabled(vision.isStarting || model.recorder.isRecordingVideo)
                    Text(status).foregroundStyle(.secondary)
                }
                if let error = vision.error {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
                HStack(alignment: .center, spacing: 16) {
                    FacePreviewView(landmarks: vision.latestLandmarks,
                                    placeholder: vision.faceDetected ? "Waiting for landmarks…" : status)
                    VStack(spacing: 8) {
                        feature("Lip opening", vision.latest?.lipOpen)
                        feature("Lip width", vision.latest?.lipWidth)
                        feature("Lip area", vision.latest?.lipArea)
                        feature("Roundness", vision.latest?.roundness)
                        feature("Jaw drop", vision.latest?.jawDrop)
                    }
                }
                VisualPlot(samples: vision.history, frameTime: vision.latestFrameTime,
                           placeholder: vision.isRunning && vision.faceDetected ? "Waiting for measurements…" : status)
            }
            .font(.callout.monospacedDigit())
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(6)
        }
    }

    private func feature(_ label: String, _ value: Double?) -> some View {
        LabeledContent(label, value: value.map { String(format: "%.3f", $0) } ?? "—")
    }
}

private struct MicrophoneCard: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var audio = model.audio
        GroupBox("Microphone") {
            VStack(alignment: .leading, spacing: 10) {
                Picker("Input", selection: $audio.selectedDeviceID) {
                    Text("System default").tag(AudioDeviceID?.none)
                    ForEach(audio.devices) { device in
                        Text(device.name).tag(Optional(device.id))
                    }
                }
                HStack {
                    Button(audio.isRunning ? "Stop Mic" : "Start Mic") {
                        Task { await model.toggleMic() }
                    }
                    Button("Refresh", systemImage: "arrow.clockwise") { audio.refreshDevices() }
                        .labelStyle(.iconOnly)
                    LevelMeter(value: Double(audio.level))
                }
                if let name = audio.activeDeviceName {
                    Text("Capturing from \(name)").font(.caption).foregroundStyle(.secondary)
                }
                if let error = audio.error ?? model.transcriber.error {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
                Text("Selecting AirPods as input switches them to the Bluetooth headset profile, which can lower playback quality.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(6)
        }
    }
}

private struct RecordingCard: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var recorder = model.recorder
        GroupBox("Experiment recording") {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Picker("Condition", selection: $recorder.condition) {
                        ForEach(SessionRecorder.Condition.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .disabled(recorder.isRecording)
                }
                TextField("Prompt / what you're saying (e.g. “yes no yes stop”)", text: $recorder.prompt)
                    .textFieldStyle(.roundedBorder)
                HStack {
                    Button {
                        recorder.isRecording ? recorder.stop() : recorder.start(audio: model.audio, vision: model.vision)
                    } label: {
                        Label(recorder.isRecording ? "Stop" : "Record",
                              systemImage: recorder.isRecording ? "stop.fill" : "record.circle")
                    }
                    .tint(recorder.isRecording ? .red : .accentColor)
                    .buttonStyle(.borderedProminent)
                    .disabled(recorder.isFinalizing)

                    if recorder.isRecording, let startedAt = recorder.startedAt {
                        Text(startedAt, style: .timer).monospacedDigit()
                        Text("· \(recorder.motionCount) samples · \(recorder.eventCount) marks")
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if let url = recorder.lastSessionURL {
                        Button("Show Last Session") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                    }
                }
                Toggle("Save camera video locally", isOn: $recorder.includeVideo)
                    .disabled(recorder.isRecording || recorder.isFinalizing)
                if recorder.isFinalizing {
                    Text("Saving camera video…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Text("Hold Space to mark each utterance. Audio is saved when the microphone is running.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let error = recorder.error {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(6)
        }
    }
}
