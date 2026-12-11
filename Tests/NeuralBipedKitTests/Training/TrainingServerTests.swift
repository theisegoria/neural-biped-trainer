import Darwin
import Foundation
import Testing
@testable import NeuralBipedKit

/// The control and viewer servers over real Unix sockets.
@Suite(.serialized) struct TrainingServerTests {
    static func waitUntil(_ seconds: Double = 5, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            usleep(5_000)
        }
        return condition()
    }

    static func frame(step: UInt64, bodies: Int = 2) -> FramePacket {
        FramePacket(step: step, time: Double(step) / 60, bodyPositions: .init(repeating: 0.5, count: 3 * bodies),
                    bodyOrientations: .init(repeating: 0.5, count: 4 * bodies), command: [0, 0, 0], rewardTerms: [0, 0])
    }

    static let header = FrameHeader(bodyNames: ["world", "mass"], rewardTermNames: ["tracking", "effort"], commandCount: 3,
                                    shapes: [FrameHeader.Shape(bodyIndex: 1, kind: .sphere, size: SIMD3(0.1, 0, 0))])

    @Test func controlCommandsAreAcceptedOrRejectedWithAReason() throws {
        let run = TrainingFixtures.folder("control")
        let url = RunLayout.controlSocket(for: run)
        // A stale file where the socket goes is replaced.
        try UnixSocket.prepareDirectory(url.deletingLastPathComponent())
        try Data("stale".utf8).write(to: url)
        let control = RunControl(environmentCount: 4, evaluatorAvailable: false)
        let server = try ControlServer(url: url, handler: control.handle)
        defer { server.stop() }

        var info = stat()
        #expect(lstat(url.deletingLastPathComponent().path, &info) == 0 && info.st_mode & 0o777 == 0o700)

        let client = try SocketClient(url)
        #expect(try client.command(.pause).accepted)
        #expect(control.isPaused)
        #expect(try client.command(.resume).accepted)
        #expect(!control.isPaused)
        #expect(try client.command(.view(environment: 3)).accepted)
        #expect(control.viewedEnvironment == 3)
        let outOfRange = try client.command(.view(environment: 9))
        #expect(!outOfRange.accepted && outOfRange.message?.contains("0...3") == true)
        #expect(try !client.command(.evaluate).accepted)
        #expect(try client.command(.push(x: 10, y: 0, z: 0)).accepted)
        #expect(control.takePush()?.environment == 3)
        #expect(control.takePush() == nil)
        #expect(!control.handle(.push(x: .nan, y: 0, z: 0)).accepted)
        #expect(!control.handle(.push(x: 1_500, y: 1_500, z: 0)).accepted)
        #expect(try !client.command(.assist(strength: 2)).accepted)
        #expect(try client.command(.assist(strength: 0.25)).accepted)
        #expect(control.assistOverride == 0.25)
        #expect(try client.command(.assist(strength: nil)).accepted)
        #expect(control.assistOverride == nil)

        // A malformed line is answered and the connection stays usable.
        client.send("{\"jump\":{}}")
        let reply = try FormatsJSON.decoder().decode(RunControlReply.self, from: Data(try #require(client.readLine()).utf8))
        #expect(!reply.accepted && reply.message?.contains("Not a run control command") == true)

        // A second client at the same time.
        let other = try SocketClient(url)
        #expect(try other.command(.checkpoint).accepted)
        #expect(try client.command(.stop).accepted)

        control.markEnded()
        let ended = try other.command(.pause)
        #expect(!ended.accepted && ended.message == "The run has ended.")
    }

    @Test func viewerSendsTheHeaderThenFramesAndLateJoinersGetTheLatest() throws {
        let run = TrainingFixtures.folder("viewer")
        let server = try ViewerServer(url: RunLayout.viewerSocket(for: run), header: Self.header, maximumRate: 60)
        defer { server.stop() }
        #expect(!server.wantsFrame())

        var first: SocketClient? = try SocketClient(server.url)
        let second = try SocketClient(server.url)
        #expect(Self.waitUntil { server.clientCount == 2 })
        #expect(server.wantsFrame())
        try server.publish(Self.frame(step: 1))
        #expect(!server.wantsFrame()) // within 1/60 s of the last frame

        for client in [first, second].compactMap({ $0 }) {
            let packets = client.packets(upTo: 2, quiet: 2)
            #expect(packets.count == 2)
            #expect(try FrameHeader(decoding: packets[0]) == Self.header)
            #expect(try FramePacket(decoding: packets[1]).step == 1)
        }

        try server.publish(Self.frame(step: 7))
        let late = try SocketClient(server.url)
        let packets = late.packets(upTo: 2, quiet: 2)
        #expect(packets.count == 2)
        #expect(packets.first.map { FramePacketKind.of($0) } == .header)
        #expect(try packets.last.map { try FramePacket(decoding: $0).step } == 7)

        // A client that disconnects is dropped.
        #expect(server.clientCount == 3)
        first = nil
        #expect(Self.waitUntil { server.clientCount == 2 })
    }

    @Test func slowClientsGetTheNewestFrameNotABacklog() throws {
        let run = TrainingFixtures.folder("slow")
        let server = try ViewerServer(url: RunLayout.viewerSocket(for: run), header: Self.header, maximumRate: 1000)
        defer { server.stop() }
        let slow = try SocketClient(server.url)
        #expect(Self.waitUntil { server.clientCount == 1 })
        // ~112 KB frames, far more than the socket buffers hold, published while the client reads nothing.
        for step in 1...40 {
            try server.publish(Self.frame(step: UInt64(step), bodies: 4000))
            usleep(2_000)
        }
        #expect(server.publishedCount == 40)
        let packets = slow.packets(upTo: 50, quiet: 1.5)
        let steps = try packets.dropFirst().map { try FramePacket(decoding: $0).step }
        #expect(packets.first.map { FramePacketKind.of($0) } == .header)
        #expect(steps.last == 40)
        #expect(steps.count <= 3, "received \(steps)") // at most the frame in flight, maybe one more, then the newest
    }
}
