import XCTest
@testable import Subvox

final class DecodingTests: XCTestCase {
    func testLegacyDatasetDecodesWithoutVisual() throws {
        let template = Template(label: "是", samples: [MotionSample(t: 1)])
        let data = try JSONEncoder().encode(Dataset(vocabulary: ["是"], templates: [template]))
        let json = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertFalse(json.contains("visual"))
        let decoded = try JSONDecoder().decode(Dataset.self, from: Data(json.utf8))
        XCTAssertNil(decoded.templates[0].samples[0].visual)
    }

    func testVisualFramesFillMissingValuesAtBothEnds() {
        var samples = (0..<5).map { MotionSample(t: Double($0)) }
        samples[1].visual = VisualSample(t: 1, lipOpen: 2, lipWidth: 1, lipArea: 1, roundness: 1, jawDrop: 1)
        samples[3].visual = VisualSample(t: 3, lipOpen: 4, lipWidth: 1, lipArea: 1, roundness: 1, jawDrop: 1)
        let frames = MotionFeatures.frames(samples, set: [.rotation, .visual])
        XCTAssertEqual(frames.map(\.count), [8, 8, 8, 8, 8])
        for (actual, expected) in zip(frames.map { $0[3] }, [-0.8, -0.8, -0.8, 1.2, 1.2]) {
            XCTAssertEqual(actual, expected, accuracy: 1e-12)
        }
        XCTAssertTrue(MotionFeatures.frames([MotionSample(t: 0)], set: [.rotation, .visual]).isEmpty)
        XCTAssertEqual(FeatureSet.all.rawValue, 7)
    }

    func testVisualEligibilityUsesOriginalSeventyPercent() throws {
        func partial(_ frequency: Double, axis: Int, count: Int) -> Template {
            var samples = Array(visualTake(frequency, axis: axis).prefix(10))
            for i in count..<samples.count { samples[i].visual = nil }
            return Template(label: axis == 0 ? "yes" : "no", samples: samples)
        }
        let good = [partial(2, axis: 0, count: 8), partial(3, axis: 1, count: 8)]
        let bad = [partial(2, axis: 0, count: 5), partial(3, axis: 1, count: 5)]
        let set: FeatureSet = [.rotation, .visual]
        let classifier = try XCTUnwrap(TemplateClassifier(templates: good + bad, featureSet: set))
        XCTAssertEqual(classifier.labels, ["no", "yes"])
        XCTAssertNil(TemplateClassifier(templates: bad, featureSet: set))
        let evaluation = try XCTUnwrap(Evaluation.run(templates: good + good + bad, featureSet: set, permutations: 1))
        XCTAssertEqual(evaluation.templateCount, 4)
        XCTAssertNil(Evaluation.run(templates: good + bad, featureSet: set, permutations: 1))
    }

    /// A synthetic "word": a burst of rotation at `frequency` cycles over the segment.
    private func take(_ frequency: Double, axis: Int, frames: Int = 30, noise: Double = 0.01) -> [MotionSample] {
        (0..<frames).map { i in
            let t = Double(i) / 25
            let envelope = sin(Double.pi * Double(i) / Double(frames - 1))
            let v = 0.2 * envelope * sin(2 * .pi * frequency * Double(i) / Double(frames))
            let jitter = { Double.random(in: -noise...noise) }
            var rotation = (jitter(), jitter(), jitter())
            switch axis {
            case 0: rotation.0 += v
            case 1: rotation.1 += v
            default: rotation.2 += v
            }
            return MotionSample(t: t, rotation: rotation)
        }
    }

    private func visualTake(_ frequency: Double, axis: Int) -> [MotionSample] {
        take(frequency, axis: axis, noise: 0).map { sample in
            var sample = sample
            sample.visual = VisualSample(t: sample.t, lipOpen: frequency, lipWidth: 1,
                                         lipArea: frequency, roundness: 1, jawDrop: frequency)
            return sample
        }
    }

    func testVisualClassifierUsesOnlyCompleteVisualTemplates() throws {
        let templates = [
            Template(label: "legacyA", samples: take(2, axis: 0)),
            Template(label: "legacyB", samples: take(3, axis: 1)),
            Template(label: "visualA", samples: visualTake(2, axis: 0)),
            Template(label: "visualB", samples: visualTake(3, axis: 1))
        ]
        let classifier = try XCTUnwrap(TemplateClassifier(templates: templates, featureSet: [.rotation, .visual]))
        XCTAssertEqual(classifier.labels, ["visualA", "visualB"])
        XCTAssertEqual(classifier.rank(visualTake(2, axis: 0)).map(\.label).sorted(), ["visualA", "visualB"])
        XCTAssertNil(Evaluation.run(templates: templates, featureSet: [.rotation, .visual], permutations: 1))
        let evaluation = try XCTUnwrap(Evaluation.run(
            templates: templates + Array(templates.suffix(2)), featureSet: [.rotation, .visual], permutations: 1))
        XCTAssertEqual(evaluation.labels, ["visualA", "visualB"])
        XCTAssertEqual(evaluation.templateCount, 4)
    }

    func testVisualClassifierRejectsLegacyTemplates() {
        let legacy = [Template(label: "yes", samples: take(2, axis: 0)),
                      Template(label: "no", samples: take(3, axis: 1))]
        XCTAssertNil(TemplateClassifier(templates: legacy, featureSet: [.rotation, .visual]))
        XCTAssertNil(Evaluation.run(templates: legacy, featureSet: [.rotation, .visual], permutations: 1))
    }

    func testIMUClassifierStillUsesLegacyTemplates() throws {
        let legacy = [Template(label: "yes", samples: take(2, axis: 0)),
                      Template(label: "no", samples: take(3, axis: 1))]
        let classifier = try XCTUnwrap(TemplateClassifier(templates: legacy, featureSet: .rotation))
        XCTAssertEqual(classifier.labels, ["no", "yes"])
        XCTAssertEqual(classifier.rank(take(2, axis: 0, noise: 0)).count, 2)
    }

    func testDTWIdenticalIsZeroAndWarpTolerant() {
        let a = MotionFeatures.frames(take(2, axis: 0, noise: 0), set: .rotation)
        let stretched = MotionFeatures.frames(take(2, axis: 0, frames: 40, noise: 0), set: .rotation)
        let other = MotionFeatures.frames(take(2, axis: 1, noise: 0), set: .rotation)
        XCTAssertEqual(DTW.distance(a, a), 0, accuracy: 1e-12)
        XCTAssertLessThan(DTW.distance(a, stretched), DTW.distance(a, other))
    }

    func testClassifierSeparatesDistinctWords() throws {
        var templates: [Template] = []
        for _ in 0..<6 {
            templates.append(Template(label: "yes", samples: take(2, axis: 0)))
            templates.append(Template(label: "no", samples: take(3, axis: 1)))
        }
        let classifier = try XCTUnwrap(TemplateClassifier(templates: templates, featureSet: .all))
        let prediction = classifier.predict(take(3, axis: 1), maxDistance: 10, minConfidence: 0)
        XCTAssertEqual(prediction.best?.label, "no")
        XCTAssertTrue(prediction.accepted)
    }

    func testEvaluationBeatsChanceOnlyWhenSignalExists() throws {
        var real: [Template] = []
        var noise: [Template] = []
        for _ in 0..<8 {
            real.append(Template(label: "yes", samples: take(2, axis: 0)))
            real.append(Template(label: "no", samples: take(3, axis: 2)))
            noise.append(Template(label: "yes", samples: take(0, axis: 0, noise: 0.05)))
            noise.append(Template(label: "no", samples: take(0, axis: 0, noise: 0.05)))
        }
        let signal = try XCTUnwrap(Evaluation.run(templates: real, featureSet: .all, permutations: 200))
        XCTAssertGreaterThan(signal.accuracy, 0.9)
        XCTAssertLessThan(signal.pValue, 0.01)

        let null = try XCTUnwrap(Evaluation.run(templates: noise, featureSet: .all, permutations: 200))
        XCTAssertGreaterThan(null.pValue, 0.01)
    }

    func testTrimDropsQuietPadding() {
        let quiet = (0..<20).map { MotionSample(t: Double($0) / 25) }
        let burst = take(2, axis: 0, noise: 0).map { s -> MotionSample in
            var s = s; s.t += 0.8; return s
        }
        let trimmed = MotionFeatures.trim(quiet + burst + quiet.map { var s = $0; s.t += 2; return s })
        XCTAssertLessThan(trimmed.count, 40)
        XCTAssertGreaterThanOrEqual(trimmed.count, 20)
    }
}
