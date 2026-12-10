#include <metal_stdlib>
using namespace metal;

// One pair of float4s per influence, then one pair per simulated body.
// RealityKit's interleaved position and normal each occupy exactly 12 bytes.
struct Influence { float4 positionWeight; float4 normalBody; };
struct Joint { float4 orientation; float4 translation; };
struct Vertex { packed_float3 position; packed_float3 normal; };

inline float3 rotateVector(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

kernel void deformStageSkin(device const Influence *influences [[buffer(0)]],
                            constant Joint *joints [[buffer(1)]],
                            device Vertex *vertices [[buffer(2)]],
                            constant uint2 &counts [[buffer(3)]],
                            uint vertexIndex [[thread_position_in_grid]]) {
    float3 position = 0.0f, normal = 0.0f;
    for (uint slot = 0; slot < counts.y; ++slot) {
        Influence influence = influences[vertexIndex * counts.y + slot];
        float weight = influence.positionWeight.w;
        if (weight == 0) break;
        uint body = uint(influence.normalBody.w);
        if (body >= counts.x) continue;
        Joint joint = joints[body];
        position += (rotateVector(joint.orientation, influence.positionWeight.xyz) + joint.translation.xyz) * weight;
        normal += rotateVector(joint.orientation, influence.normalBody.xyz) * weight;
    }
    float lengthSquared = dot(normal, normal);
    vertices[vertexIndex].position = position;
    vertices[vertexIndex].normal = lengthSquared > 1e-12f ? normal * rsqrt(lengthSquared) : normal;
}
