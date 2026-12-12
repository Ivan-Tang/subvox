import Foundation

@main
struct TemplateBaseline {
    static func main() throws {
        guard CommandLine.arguments.count == 2 else {
            FileHandle.standardError.write(Data("Usage: template-baseline DATASET.json\n".utf8))
            exit(2)
        }
        let input = URL(fileURLWithPath: CommandLine.arguments[1])
        let dataset = try JSONDecoder().decode(Dataset.self, from: Data(contentsOf: input))
        let eligible = dataset.templates.filter(\.hasSufficientVisual)
        let groups = Dictionary(grouping: eligible, by: \.label)
        guard groups.count >= 2, groups.values.allSatisfy({ $0.count >= 3 }) else {
            FileHandle.standardError.write(Data("Need at least two labels with three visually eligible takes each.\n".utf8))
            exit(2)
        }
        let testIDs = Set(groups.values.flatMap { group in
            group.sorted {
                if $0.createdAt == $1.createdAt { return $0.id.uuidString < $1.id.uuidString }
                return $0.createdAt < $1.createdAt
            }.suffix(2).map(\.id)
        })
        let train = eligible.filter { !testIDs.contains($0.id) }
        let test = eligible.filter { testIDs.contains($0.id) }
        print("train=\(train.count) test=\(test.count) labels=\(groups.count)")
        print("features,correct,total,accepted,accepted_correct")
        for (name, features) in [
            ("vision", FeatureSet.visual),
            ("imu", .all),
            ("fusion", .all.union(.visual)),
        ] {
            guard let classifier = TemplateClassifier(
                templates: train, featureSet: features, trimUsingMotion: false
            ) else { continue }
            var correct = 0
            var accepted = 0
            var acceptedCorrect = 0
            for take in test {
                let prediction = classifier.predict(take.samples, maxDistance: 1.5, minConfidence: 0.05)
                let hit = prediction.best?.label == take.label
                if hit { correct += 1 }
                if prediction.accepted {
                    accepted += 1
                    if hit { acceptedCorrect += 1 }
                }
            }
            print("\(name),\(correct),\(test.count),\(accepted),\(acceptedCorrect)")
        }
    }
}
