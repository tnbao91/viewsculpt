// Stream of indexed triangles in camera space. Output float4(normal, depth).
import Foundation
import Metal

let size = Int(CommandLine.arguments[1])!
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let library = try device.makeLibrary(source: """
#include <metal_stdlib>
using namespace metal;
struct Vertex { packed_float3 position, normal; };
struct Out { float4 position [[position]]; float4 sample; };
vertex Out project(uint i [[vertex_id]], device const Vertex *v [[buffer(0)]]) {
    float3 p = v[i].position;
    return {float4(p.xy, 0.5f - p.z * 0.25f, 1), float4(v[i].normal, p.z)};
}
fragment float4 shade(Out in [[stage_in]], bool front [[front_facing]]) {
    return float4(front ? in.sample.xyz : -in.sample.xyz, in.sample.w);
}
""", options: nil)
let config = MTLRenderPipelineDescriptor()
config.vertexFunction = library.makeFunction(name: "project")
config.fragmentFunction = library.makeFunction(name: "shade")
config.colorAttachments[0].pixelFormat = .rgba32Float
config.depthAttachmentPixelFormat = .depth32Float
let pipeline = try device.makeRenderPipelineState(descriptor: config)
let depth = MTLDepthStencilDescriptor()
depth.isDepthWriteEnabled = true
depth.depthCompareFunction = .less
let state = device.makeDepthStencilState(descriptor: depth)!
func target(_ format: MTLPixelFormat) -> MTLTexture {
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size, height: size, mipmapped: false)
    desc.usage = .renderTarget
    desc.storageMode = format == .depth32Float ? .private : .shared
    return device.makeTexture(descriptor: desc)!
}
let pass = MTLRenderPassDescriptor()
let color = target(.rgba32Float)
pass.colorAttachments[0].texture = color
pass.colorAttachments[0].loadAction = .clear
pass.colorAttachments[0].clearColor = MTLClearColorMake(0,0,0,-10)
pass.colorAttachments[0].storeAction = .store
pass.depthAttachment.texture = target(.depth32Float)
pass.depthAttachment.loadAction = .clear
pass.depthAttachment.clearDepth = 1
let stdinFile = FileHandle.standardInput
func buffer(_ count: Int) -> MTLBuffer {
    let data = stdinFile.readData(ofLength: count)
    precondition(data.count == count)
    return data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: count)! }
}
while true {
    let header = stdinFile.readData(ofLength: 12)
    if header.isEmpty { break }
    guard header.count == 12 else { break }
    let counts = header.withUnsafeBytes { $0.loadUnaligned(as: SIMD2<UInt32>.self) }
    let single = Int(header.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) })
    let vertices = buffer(Int(counts.x) * 24)
    let indices = buffer(Int(counts.y) * 4)
    try autoreleasepool {
        let cmd = queue.makeCommandBuffer()!
        let encoder = cmd.makeRenderCommandEncoder(descriptor: pass)!
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(state)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.back)
        encoder.setVertexBuffer(vertices, offset: 0, index: 0)
        if single > 0 {
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: single,
                indexType: .uint32, indexBuffer: indices, indexBufferOffset: 0)
        }
        let double = Int(counts.y) - single
        if double > 0 {
            encoder.setCullMode(.none)
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: double,
                indexType: .uint32, indexBuffer: indices, indexBufferOffset: single * 4)
        }
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let error = cmd.error { throw error }
        var pixels = Data(count: size * size * 16)
        pixels.withUnsafeMutableBytes {
            color.getBytes($0.baseAddress!, bytesPerRow: size * 16, from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        }
        FileHandle.standardOutput.write(pixels)
    }
}
