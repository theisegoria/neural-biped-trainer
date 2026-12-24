import Foundation

/// Versioned observation contract shared by training, evaluation and exported runners.
/// Coordinates are metres in the horizontal heading frame (+forward, +left).
extension BipedEnvironmentConfiguration {
    public struct TerrainSensing: Codable, Sendable, Equatable {
        public let version: Int
        public init(version: Int = 1) { self.version = version }
        public static let forward: [Double] = [-0.24, 0, 0.24, 0.48, 0.72, 0.96, 1.20]
        public static let lateral: [Double] = [-0.30, -0.15, 0, 0.15, 0.30]
        public static let count = forward.count * lateral.count

        public func validate() throws {
            guard version == 1 else { throw BipedError("Unsupported terrain sensor version.") }
        }

        /// A host supplies the 35 heights relative to the surface under the root, in row-major order.
        public func validate(samples: [Float]) throws {
            try validate()
            guard samples.count == Self.count, samples.allSatisfy(\.isFinite) else {
                throw BipedError("Expected 35 finite terrain heights in metres.")
            }
        }
    }
}

extension BipedEnvironmentConfiguration.Terrain {
    public enum Kind: String, Codable, Sendable, CaseIterable {
        case uneven, rampUp, rampDown, stairsUp, stairsDown

        public var usesSteps: Bool { self == .stairsUp || self == .stairsDown }
        var descending: Bool { self == .stairsDown || self == .rampDown }
    }

    /// Stable wire order shared by the worker pool and the live preview.
    public static let trainingOrder: [Kind?] = [nil, .uneven, .rampUp, .rampDown, .stairsUp, .stairsDown]

    public static func course(_ kind: Kind, seed: UInt64) -> Self {
        var rng = SeededGenerator(seed: seed)
        let fraction = Double(rng.next() >> 40) / Double(1 << 24)
        let height: Double
        switch kind {
        case .uneven: height = 0.025 + 0.045 * fraction
        case .rampUp, .rampDown: height = 0.28 + 0.32 * fraction
        case .stairsUp, .stairsDown: height = 0.09 + 0.07 * fraction
        }
        var result = Self(amplitude: height, cellSize: kind.usesSteps ? 0.32 : 0.2, seed: seed)
        result.kind = kind
        result.approach = 0.8 + 0.2 * Double(rng.next() % 4)
        return result
    }

    public var entryX: Double { approach ?? 1 }
    public var exitX: Double { entryX + (kind?.usesSteps == true ? 6 * cellSize : 3.2) }
    public static let halfWidth = 4.0
    public static let halfLength = 12.0

    func checkGeometry() throws {
        guard amplitude.isFinite, amplitude > 0, amplitude <= 1, cellSize.isFinite, (0.05...2).contains(cellSize),
              entryX.isFinite, (0.5...3).contains(entryX), exitX < Self.halfLength - 1 else {
            throw BipedError("Invalid terrain height, grid size or approach distance.")
        }
        if kind?.usesSteps == true && (amplitude > 0.25 || !(0.2...0.6).contains(cellSize)) {
            throw BipedError("Stairs need a riser up to 25 cm and treads from 20 to 60 cm.")
        }
    }

    /// A staircase has vertical risers. An inclined height field would let a shoe slide up the edge.
    func steps() throws -> [SimulationOptions.TerrainBox] {
        try checkGeometry()
        guard let kind, kind.usesSteps else { return [] }
        return (0..<6).map { i in
            let j = Double(i)
            let start = kind.descending ? -Self.halfLength : entryX + j * cellSize
            let end = kind.descending ? entryX + (5 - j) * cellSize : Self.halfLength
            return .init(name: "stair_\(i)", center: .init((start + end) / 2, 0, (j + 0.5) * amplitude),
                         halfExtents: .init((end - start) / 2, Self.halfWidth, amplitude / 2))
        }
    }

    func routeField(_ kind: Kind) throws -> SimulationOptions.HeightField {
        guard !kind.usesSteps else { throw BipedError("Use the staircase boxes for this course.") }
        let rows = kind == .uneven ? 41 : 3
        let columns = 121
        var result = SimulationOptions.HeightField(rows: rows, columns: columns,
            halfSize: .init(Self.halfLength, Self.halfWidth), maxElevation: amplitude, baseDepth: 0.1)
        var rng = SeededGenerator(seed: seed)
        var values = [Double]()
        values.reserveCapacity(rows * columns)
        for _ in 0..<rows {
            for column in 0..<columns {
                let x = Double(column) * 0.2 - Self.halfLength
                if kind == .uneven {
                    let edge = max(0, min(1, (x - entryX) / 0.6, (exitX - x) / 0.6))
                    values.append(edge * Double(rng.next() >> 40) / Double(1 << 24))
                } else {
                    let t = max(0, min(1, (x - entryX) / (exitX - entryX)))
                    values.append(kind.descending ? 1 - t : t)
                }
            }
        }
        result.elevation = values
        return result
    }
}

/// One immutable surface per course, shared by all workers using that model.
public struct TerrainSurface: Sendable {
    public let field: SimulationOptions.HeightField?
    public let boxes: [SimulationOptions.TerrainBox]
    private let heights: [Double]

    public init(_ terrain: BipedEnvironmentConfiguration.Terrain?) throws {
        boxes = try terrain?.steps() ?? []
        field = boxes.isEmpty ? try terrain?.field() : nil
        heights = field?.surfaceHeights ?? []
        if field != nil && heights.isEmpty { throw BipedError("Missing terrain heights.") }
    }

    /// Same triangle split and row reversal as the compiled MuJoCo grid. Outside the course is the base plane.
    public func height(x: Double, y: Double) -> Double {
        guard x.isFinite, y.isFinite else { return .nan }
        guard let f = field else {
            for box in boxes.reversed() where abs(x - box.center.x) <= box.halfExtents.x &&
                abs(y - box.center.y) <= box.halfExtents.y {
                return box.center.z + box.halfExtents.z
            }
            return 0
        }
        guard abs(x) <= f.halfSize.x, abs(y) <= f.halfSize.y else { return 0 }
        let u = (x / f.halfSize.x + 1) * Double(f.columns - 1) * 0.5
        let v = (y / f.halfSize.y + 1) * Double(f.rows - 1) * 0.5
        let c = min(Int(u), f.columns - 2), r = min(Int(v), f.rows - 2)
        let a = r * f.columns + c, d = a + f.columns
        let dx = u - Double(c), dy = v - Double(r)
        if dx >= dy {
            return heights[a] + dx * (heights[a+1] - heights[a]) + dy * (heights[d+1] - heights[a+1])
        }
        return heights[a] + dx * (heights[d+1] - heights[d]) + dy * (heights[d] - heights[a])
    }

    /// No temporary array on the physics loop.
    func sample(at point: SIMD2<Double>, heading: SIMD2<Double>, emit: (Double) -> Void) {
        typealias Sensor = BipedEnvironmentConfiguration.TerrainSensing
        let base = height(x: point.x, y: point.y)
        for forward in Sensor.forward {
            let p = point + forward * heading
            for left in Sensor.lateral {
                emit(height(x: p.x - heading.y * left, y: p.y + heading.x * left) - base)
            }
        }
    }

    public func samples(at point: SIMD2<Double>, heading: SIMD2<Double>) throws -> [Float] {
        let length = (heading * heading).sum().squareRoot()
        guard length.isFinite && length > 1e-6 else { throw BipedError("Invalid terrain sensor heading.") }
        var result = [Float]()
        sample(at: point, heading: heading / length) { result.append(Float($0)) }
        try BipedEnvironmentConfiguration.TerrainSensing().validate(samples: result)
        return result
    }
}

extension TerrainSurface {
    /// Check actual geometry at environment creation so a sensor cannot silently see a different route.
    func validate(model: MuJoCoModel) throws {
        let m = model.pointer.pointee
        if let field {
            guard m.nhfield == 1, m.hfield_nrow[0] == field.rows, m.hfield_ncol[0] == field.columns,
                  abs(m.hfield_size[0] - field.halfSize.x) < 1e-6, abs(m.hfield_size[1] - field.halfSize.y) < 1e-6,
                  heights.indices.allSatisfy({ abs(Double(m.hfield_data[$0]) * m.hfield_size[2] - heights[$0]) < 1e-5 })
            else { throw BipedError("The sensor grid does not match the physics height field.") }
        } else if m.nhfield != 0 { throw BipedError("Unexpected physics height field.") }
        for box in boxes {
            let geom = try model.requireID(of: .geom, named: box.name)
            for axis in 0..<3 {
                guard abs(m.geom_pos[3*geom+axis] - box.center[axis]) < 1e-6,
                      abs(m.geom_size[3*geom+axis] - box.halfExtents[axis]) < 1e-6 else {
                    throw BipedError("The sensor grid does not match the stair geometry.")
                }
            }
        }
        if boxes.isEmpty && model.id(of: .geom, named: "stair_0") != nil {
            throw BipedError("Unexpected stairs in the physics model.")
        }
    }
}
