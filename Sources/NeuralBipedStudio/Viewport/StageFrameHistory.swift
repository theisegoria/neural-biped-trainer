import NeuralBipedKit

/// The last few hundred frames shown, for "save the last N seconds" clips. Slots are reused: recording a frame
/// copies its arrays into storage that has already grown to size, so it does not allocate in steady state.
struct StageFrameHistory: Sendable {
    let capacity: Int
    private var slots: [FramePacket]
    private var head = 0
    private(set) var count = 0

    init(capacity: Int = 900) {
        self.capacity = max(capacity, 2)
        slots = Array(repeating: FramePacket(), count: max(capacity, 2))
    }

    /// Frame `i`, oldest first.
    subscript(i: Int) -> FramePacket { slots[(head + i) % capacity] }

    var newest: FramePacket? { count > 0 ? self[count - 1] : nil }

    mutating func record(_ frame: FramePacket) {
        let i: Int
        if count == capacity {
            i = head
            head = (head + 1) % capacity
        } else {
            i = (head + count) % capacity
            count += 1
        }
        slots[i].liveCourseSlot = frame.liveCourseSlot
        slots[i].step = frame.step
        slots[i].time = frame.time
        slots[i].centerOfMass = frame.centerOfMass
        Self.copy(frame.bodyPositions, into: &slots[i].bodyPositions)
        Self.copy(frame.bodyOrientations, into: &slots[i].bodyOrientations)
        Self.copy(frame.contacts, into: &slots[i].contacts)
        Self.copy(frame.command, into: &slots[i].command)
        Self.copy(frame.rewardTerms, into: &slots[i].rewardTerms)
    }

    mutating func removeAll() {
        head = 0
        count = 0
    }

    /// The frames of one continuous stretch ending at the newest frame and covering at most `seconds` of
    /// simulation time. A reset (time going backwards) ends the stretch.
    func recent(seconds: Double) -> [FramePacket] {
        guard count > 0 else { return [] }
        var first = count - 1
        let end = self[count - 1].time
        while first > 0 {
            let previous = self[first - 1].time
            if previous > self[first].time || end - previous > seconds { break }
            first -= 1
        }
        return (first..<count).map { self[$0] }
    }

    /// Copies `source` into `target`, reusing its storage when it has room.
    private static func copy(_ source: [Float], into target: inout [Float]) {
        if target.count == source.count {
            for i in source.indices { target[i] = source[i] }
        } else {
            target.removeAll(keepingCapacity: true)
            target.append(contentsOf: source)
        }
    }
}
