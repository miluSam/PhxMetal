//
//  PhxMTLRuntime.h — Standalone Open-Source Direct-PM4 Metal Runtime for AMD Phoenix (Radeon 780M).
//  Pipeline: Apple AIR -> air2aco (Mesa NIR -> Mesa ACO -> RDNA3 gfx1103 ISA) -> Raw GFX11 PM4 -> PhxBringup.
//  100% native clean-room RDNA3 Metal runtime over PhxGPU.kext.
//
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

NS_ASSUME_NONNULL_BEGIN

@class PhxMTLDevice;
@class PhxMTLBuffer;
@class PhxMTLTexture;
@class PhxMTLSamplerState;
@class PhxMTLLibrary;
@class PhxMTLFunction;
@class PhxMTLComputePipelineState;
@class PhxMTLRenderPipelineState;
@class PhxMTLCommandQueue;
@class PhxMTLCommandBuffer;
@class PhxMTLComputeCommandEncoder;
@class PhxMTLRenderCommandEncoder;

@interface PhxMTLBuffer : NSObject
@property (nonatomic, readonly) NSUInteger length;
@property (nonatomic, readonly) uint64_t gpuAddress;
- (void *)contents;
@end

@interface PhxMTLTexture : NSObject
@property (nonatomic, readonly) NSUInteger width;
@property (nonatomic, readonly) NSUInteger height;
@property (nonatomic, readonly) NSUInteger bytesPerRow;
@property (nonatomic, readonly) MTLPixelFormat pixelFormat;
@property (nonatomic, readonly) uint64_t gpuAddress;
- (void *)contents;
@end

@interface PhxMTLSamplerState : NSObject
@property (nonatomic, readonly) BOOL linearFilter;
@end

@interface PhxMTLFunction : NSObject
@property (nonatomic, readonly) NSString *name;
@property (nonatomic, readonly) MTLFunctionType functionType;
@end

@interface PhxMTLLibrary : NSObject
@property (nonatomic, readonly) NSArray<NSString *> *functionNames;
- (nullable PhxMTLFunction *)newFunctionWithName:(NSString *)name;
@end

@interface PhxMTLComputePipelineState : NSObject
@property (nonatomic, readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@property (nonatomic, readonly) NSUInteger threadExecutionWidth;
@property (nonatomic, readonly) uint64_t compileMicroseconds;
@property (nonatomic, readonly) NSUInteger isaByteLength;
@property (nonatomic, readonly) NSUInteger sgprCount;
@property (nonatomic, readonly) NSUInteger vgprCount;
@end

@interface PhxMTLRenderPipelineState : NSObject
@property (nonatomic, readonly) uint64_t vertexCompileMicroseconds;
@property (nonatomic, readonly) uint64_t fragmentCompileMicroseconds;
@property (nonatomic, readonly) NSUInteger vertexIsaByteLength;
@property (nonatomic, readonly) NSUInteger fragmentIsaByteLength;
@end

@interface PhxMTLRenderCommandEncoder : NSObject
- (void)setRenderPipelineState:(PhxMTLRenderPipelineState *)state;
- (void)setVertexBuffer:(nullable PhxMTLBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setFragmentBuffer:(nullable PhxMTLBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setFragmentTexture:(nullable PhxMTLTexture *)texture atIndex:(NSUInteger)index;
- (void)setFragmentSamplerState:(nullable PhxMTLSamplerState *)sampler atIndex:(NSUInteger)index;
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount;
- (void)endEncoding;
@end

@interface PhxMTLComputeCommandEncoder : NSObject
- (void)setComputePipelineState:(PhxMTLComputePipelineState *)state;
- (void)setBuffer:(nullable PhxMTLBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setTexture:(nullable PhxMTLTexture *)texture atIndex:(NSUInteger)index;
- (void)setSamplerState:(nullable PhxMTLSamplerState *)sampler atIndex:(NSUInteger)index;
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope;
- (void)endEncoding;
@end

@interface PhxMTLCommandBuffer : NSObject
@property (nonatomic, readonly) uint64_t gpuMicroseconds;
- (nullable PhxMTLComputeCommandEncoder *)computeCommandEncoder;
- (nullable PhxMTLRenderCommandEncoder *)renderCommandEncoderWithColorTarget:(PhxMTLTexture *)colorTarget;
- (void)dumpIb;
- (void)commit;
- (void)waitUntilCompleted;
@end

@interface PhxMTLCommandQueue : NSObject
- (nullable PhxMTLCommandBuffer *)commandBuffer;
@end

@interface PhxMTLDevice : NSObject
@property (nonatomic, readonly) NSString *name;
+ (nullable instancetype)createSystemDevice;
- (nullable PhxMTLBuffer *)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (nullable PhxMTLBuffer *)newBufferWithBytes:(const void *)pointer
                                       length:(NSUInteger)length
                                      options:(MTLResourceOptions)options;
- (nullable PhxMTLTexture *)newTexture2DWithWidth:(NSUInteger)width
                                           height:(NSUInteger)height
                                      pixelFormat:(MTLPixelFormat)pixelFormat;
- (PhxMTLSamplerState *)newSamplerStateWithLinearFilter:(BOOL)linearFilter;
- (nullable PhxMTLLibrary *)newLibraryWithAirIR:(NSString *)airText error:(NSError **)error;
- (nullable PhxMTLLibrary *)newLibraryWithMetallibData:(NSData *)data error:(NSError **)error;
- (nullable PhxMTLComputePipelineState *)newComputePipelineStateWithFunction:(PhxMTLFunction *)function
                                                        workgroupSize:(MTLSize)wgSize
                                                                error:(NSError **)error;
- (nullable PhxMTLComputePipelineState *)newComputePipelineStateWithFunction:(PhxMTLFunction *)function
                                                                       error:(NSError **)error;
- (nullable PhxMTLRenderPipelineState *)newRenderPipelineStateWithVertexFunction:(PhxMTLFunction *)vertexFunction
                                                                fragmentFunction:(PhxMTLFunction *)fragmentFunction
                                                                           error:(NSError **)error;
- (nullable PhxMTLCommandQueue *)newCommandQueue;
@end

NS_ASSUME_NONNULL_END
