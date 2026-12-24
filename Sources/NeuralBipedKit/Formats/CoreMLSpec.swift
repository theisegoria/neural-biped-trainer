import Foundation

// The subset of the Core ML model specification (coremltools `mlmodel/format`: Model.proto, FeatureTypes.proto,
// MIL.proto) needed to describe an ML Program for an MLP. Field numbers are written as named constants so each can be
// checked against the schema in one place. The schema files are not on this machine; the numbers below were checked
// behaviourally: `MLModel.compileModel(at:)` accepts the package and its predictions match the reference forward pass
// (see `CoreMLExportTests`).

enum CoreMLSpec {
    /// Model.proto `Model`.
    enum ModelField {
        static let specificationVersion = 1
        static let description = 2
        static let mlProgram = 502
    }

    /// Model.proto `ModelDescription` and `Metadata`.
    enum DescriptionField {
        static let input = 1
        static let output = 10
        static let metadata = 100
        static let metadataShortDescription = 1
        static let metadataVersionString = 2
        static let metadataAuthor = 3
        static let metadataUserDefined = 100
    }

    /// FeatureTypes.proto `FeatureDescription`, `FeatureType`, `ArrayFeatureType`, `SizeRange`.
    enum FeatureField {
        static let name = 1
        static let shortDescription = 2
        static let type = 3
        static let multiArrayType = 5
        static let arrayShape = 1
        static let arrayDataType = 2
        static let arrayEnumeratedShapes = 21
        static let arrayShapeRange = 31
        static let enumeratedShapesShapes = 1
        static let shapeShape = 1
        static let shapeRangeSizeRanges = 1
        static let sizeRangeLower = 1
        static let sizeRangeUpper = 2
        /// `ArrayFeatureType.ArrayDataType.FLOAT32` = 0x10000 | 32.
        static let float32DataType: Int64 = 65568
    }

    /// MIL.proto field numbers.
    enum MIL {
        // Program
        static let programVersion = 1
        static let programFunctions = 2
        // Function
        static let functionInputs = 1
        static let functionOpset = 2
        static let functionBlockSpecializations = 3
        // Block
        static let blockOutputs = 2
        static let blockOperations = 3
        // Operation
        static let operationType = 1
        static let operationInputs = 2
        static let operationOutputs = 3
        static let operationAttributes = 5
        // Argument and Argument.Binding
        static let argumentArguments = 1
        static let bindingName = 1
        // NamedValueType
        static let namedName = 1
        static let namedType = 2
        // ValueType
        static let valueTypeTensor = 1
        // TensorType
        static let tensorDataType = 1
        static let tensorRank = 2
        static let tensorDimensions = 3
        // Dimension
        static let dimensionConstant = 1
        static let dimensionUnknown = 2
        static let constantSize = 1
        static let unknownVariadic = 1
        // Value
        static let valueType = 2
        static let valueImmediate = 3
        // Value.ImmediateValue
        static let immediateTensor = 1
        // TensorValue
        static let tensorValueFloats = 1
        static let tensorValueBools = 3
        static let tensorValueStrings = 4
        static let tensorValueBytes = 7
        static let repeatedValues = 1
    }

    /// MIL.proto `DataType`.
    enum DataType: Int64 {
        case bool = 1
        case string = 2
        case float16 = 10
        case float32 = 11
    }

    /// A tensor dimension: fixed, or unknown (flexible batch).
    enum Dimension {
        case fixed(Int)
        case unknown
    }

    // MARK: MIL builders

    static func tensorType(_ dataType: DataType, _ dims: [Dimension]) -> ProtobufWriter {
        var t = ProtobufWriter()
        t.int(MIL.tensorDataType, dataType.rawValue)
        t.int(MIL.tensorRank, dims.count)
        for d in dims {
            t.message(MIL.tensorDimensions) { dim in
                switch d {
                case .fixed(let n): dim.message(MIL.dimensionConstant) { $0.int(MIL.constantSize, n) }
                case .unknown: dim.message(MIL.dimensionUnknown) { $0.bool(MIL.unknownVariadic, false) }
                }
            }
        }
        var v = ProtobufWriter()
        v.message(MIL.valueTypeTensor, t)
        return v
    }

    static func namedValueType(_ name: String, _ type: ProtobufWriter) -> ProtobufWriter {
        var n = ProtobufWriter()
        n.string(MIL.namedName, name)
        n.message(MIL.namedType, type)
        return n
    }

    /// Scalar boolean tensor for required matmul transpose parameters.
    static func boolValue(_ flag: Bool) -> ProtobufWriter {
        var v = ProtobufWriter()
        v.message(MIL.valueType, tensorType(.bool, []))
        v.message(MIL.valueImmediate) { imm in
            imm.message(MIL.immediateTensor) { tv in
                tv.message(MIL.tensorValueBools) { $0.packedInts(MIL.repeatedValues, [flag ? 1 : 0]) }
            }
        }
        return v
    }

    /// An immediate value: a scalar string.
    static func stringValue(_ s: String) -> ProtobufWriter {
        var v = ProtobufWriter()
        v.message(MIL.valueType, tensorType(.string, []))
        v.message(MIL.valueImmediate) { imm in
            imm.message(MIL.immediateTensor) { tv in
                tv.message(MIL.tensorValueStrings) { $0.string(MIL.repeatedValues, s) }
            }
        }
        return v
    }

    /// An immediate float tensor in `dataType` precision. Float16 values travel as raw little-endian bytes, as
    /// coremltools writes them.
    static func floatValue(_ values: [Float], shape: [Int], _ dataType: DataType) -> ProtobufWriter {
        var v = ProtobufWriter()
        v.message(MIL.valueType, tensorType(dataType, shape.map { .fixed($0) }))
        v.message(MIL.valueImmediate) { imm in
            imm.message(MIL.immediateTensor) { tv in
                switch dataType {
                case .float16:
                    var raw = Data(capacity: 2 * values.count)
                    for x in values { withUnsafeBytes(of: Float16(x).bitPattern.littleEndian) { raw.append(contentsOf: $0) } }
                    tv.message(MIL.tensorValueBytes) { $0.bytes(MIL.repeatedValues, raw) }
                case .float32, .string, .bool:
                    tv.message(MIL.tensorValueFloats) { $0.packedFloats(MIL.repeatedValues, values) }
                }
            }
        }
        return v
    }

    /// One MIL operation. `inputs` bind parameter names to earlier values by name; `attributes` are written in sorted
    /// key order.
    static func operation(_ type: String, name: String, inputs: [(String, String)], outputs: [ProtobufWriter],
                          attributes: [(String, ProtobufWriter)] = []) -> ProtobufWriter {
        var op = ProtobufWriter()
        op.string(MIL.operationType, type)
        for (parameter, source) in inputs.sorted(by: { $0.0 < $1.0 }) {
            var arg = ProtobufWriter()
            arg.message(MIL.argumentArguments) { $0.string(MIL.bindingName, source) }
            op.mapEntry(MIL.operationInputs, key: parameter, value: arg)
        }
        for o in outputs { op.message(MIL.operationOutputs, o) }
        var attrs = attributes
        attrs.append(("name", stringValue(name)))
        for (key, value) in attrs.sorted(by: { $0.0 < $1.0 }) {
            op.mapEntry(MIL.operationAttributes, key: key, value: value)
        }
        return op
    }

    // MARK: Model description builders

    /// How a feature's first (batch) dimension may vary.
    enum BatchFlexibility {
        case none
        /// Any of these batch sizes.
        case enumerated([Int])
        /// Any batch size in `lower...upper`; `upper` nil means unbounded.
        case range(lower: Int, upper: Int?)
    }

    /// A Float32 multi-array feature of shape `[batch, width]`, where `defaultBatch` is the shape's default; nil
    /// leaves the shape unstated, as a flexible model's outputs must (the program determines them).
    static func multiArrayFeature(name: String, description: String, defaultBatch: Int?, width: Int,
                                  flexibility: BatchFlexibility) -> ProtobufWriter {
        var f = ProtobufWriter()
        f.string(FeatureField.name, name)
        f.string(FeatureField.shortDescription, description)
        f.message(FeatureField.type) { type in
            type.message(FeatureField.multiArrayType) { array in
                if let defaultBatch { array.packedInts(FeatureField.arrayShape, [Int64(defaultBatch), Int64(width)]) }
                array.int(FeatureField.arrayDataType, FeatureField.float32DataType)
                switch flexibility {
                case .none: break
                case .enumerated(let sizes):
                    array.message(FeatureField.arrayEnumeratedShapes) { shapes in
                        for n in sizes {
                            shapes.message(FeatureField.enumeratedShapesShapes) {
                                $0.packedInts(FeatureField.shapeShape, [Int64(n), Int64(width)])
                            }
                        }
                    }
                case .range(let lower, let upper):
                    array.message(FeatureField.arrayShapeRange) { range in
                        range.message(FeatureField.shapeRangeSizeRanges) {
                            $0.int(FeatureField.sizeRangeLower, lower)
                            $0.int(FeatureField.sizeRangeUpper, Int64(upper ?? -1))
                        }
                        range.message(FeatureField.shapeRangeSizeRanges) {
                            $0.int(FeatureField.sizeRangeLower, width)
                            $0.int(FeatureField.sizeRangeUpper, width)
                        }
                    }
                }
            }
        }
        return f
    }
}
