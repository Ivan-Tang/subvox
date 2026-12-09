import SwiftUI

struct FacePreviewView: View {
    let landmarks: FaceLandmarks?
    let placeholder: String

    var body: some View {
        Canvas { context, size in
            guard let landmarks else { return }
            let side = max(0, min(size.width, size.height) - 20)
            let xOffset = (size.width - side) / 2
            let yOffset = (size.height - side) / 2

            func position(_ point: NormalizedPoint) -> CGPoint {
                CGPoint(x: xOffset + point.x * side, y: yOffset + (1 - point.y) * side)
            }

            func drawContour(_ points: [NormalizedPoint], color: Color, closed: Bool = false) {
                guard let first = points.first else { return }
                var path = Path()
                path.move(to: position(first))
                for point in points.dropFirst() { path.addLine(to: position(point)) }
                if closed { path.closeSubpath() }
                context.stroke(path, with: .color(color), lineWidth: 1.5)
            }

            func drawPoint(_ point: NormalizedPoint?, color: Color) {
                guard let point else { return }
                let center = position(point)
                let dot = CGRect(x: center.x - 2.5, y: center.y - 2.5, width: 5, height: 5)
                context.fill(Path(ellipseIn: dot), with: .color(color))
            }

            drawContour(landmarks.faceContour, color: .secondary)
            drawContour(landmarks.outerLips, color: .red, closed: true)
            drawContour(landmarks.innerLips, color: .orange, closed: true)
            drawPoint(landmarks.faceContour.min { $0.y < $1.y }, color: .teal)
            drawPoint(landmarks.nose.min { $0.y < $1.y }, color: .blue)
        }
        .frame(width: 160, height: 160)
        .overlay {
            if landmarks == nil {
                Text(placeholder).font(.caption).foregroundStyle(.secondary)
            }
        }
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
    }
}

struct VisualPlot: View {
    let samples: [VisualSample]
    let frameTime: TimeInterval?
    let placeholder: String

    private struct Channel {
        let name: String
        let color: Color
        let value: KeyPath<VisualSample, Double>
    }

    private static let channels = [
        Channel(name: "Opening", color: .red, value: \.lipOpen),
        Channel(name: "Width", color: .green, value: \.lipWidth),
        Channel(name: "Area", color: .blue, value: \.lipArea),
        Channel(name: "Roundness", color: .orange, value: \.roundness),
        Channel(name: "Jaw drop", color: .purple, value: \.jawDrop),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Live visual features (last 8 s)").font(.caption.weight(.semibold))
            ForEach(Self.channels, id: \.name) { channel in
                let scale = max(0.001, samples.map { abs($0[keyPath: channel.value]) }.max() ?? 0)
                HStack {
                    Label(channel.name, systemImage: "circle.fill").foregroundStyle(channel.color)
                    Spacer()
                    Text("±\(scale, specifier: "%.3f")").foregroundStyle(.secondary)
                }
                .font(.caption2.monospacedDigit())

                Canvas { context, size in
                    guard let frameTime, !samples.isEmpty else { return }
                    let mid = size.height / 2
                    var baseline = Path()
                    baseline.move(to: CGPoint(x: 0, y: mid))
                    baseline.addLine(to: CGPoint(x: size.width, y: mid))
                    context.stroke(baseline, with: .color(.secondary.opacity(0.3)), lineWidth: 0.5)

                    let duration = VisionService.historyDuration
                    var path = Path()
                    var previousTime: TimeInterval?
                    for sample in samples {
                        let point = CGPoint(
                            x: (1 - (frameTime - sample.t) / duration) * size.width,
                            y: mid - sample[keyPath: channel.value] / scale * (mid - 2))
                        if let previousTime, sample.t - previousTime <= 0.25 {
                            path.addLine(to: point)
                        } else {
                            path.move(to: point)
                        }
                        previousTime = sample.t
                    }
                    context.stroke(path, with: .color(channel.color), lineWidth: 1.2)
                }
                .frame(height: 32)
                .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
            }
            if samples.isEmpty {
                Text(placeholder).font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}
