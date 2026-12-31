// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room Open-Source macOS Metal Driver Bundle (PhxMTLDriver.bundle).
// Directly compiles Apple AIR -> Mesa NIR -> Mesa ACO -> RDNA3 ISA and emits GFX11 PM4
// straight to PhxGPU.kext (100% native clean-room stack, no translation layers).
//
#ifndef PHX_MTL_DRIVER_H
#define PHX_MTL_DRIVER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#include <IOKit/IOKitLib.h>
#include <stdint.h>

// Forward declarations of Apple Metal.framework base classes (public runtime ABI)
@interface _MTLObjectWithLabel : NSObject
@property (copy, nullable) NSString *label;
@end

@interface _MTLDevice : NSObject
- (instancetype)init;
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

@interface _MTLAllocation : _MTLObjectWithLabel
@end

@interface _MTLResource : _MTLAllocation
@end

@interface _MTLCommandQueue : _MTLObjectWithLabel
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLCommandQueueDescriptor *)desc;
@end

@interface _MTLCommandBuffer : _MTLObjectWithLabel
- (instancetype)initWithQueue:(id<MTLCommandQueue>)queue retainedReferences:(BOOL)retained;
- (void)didCompleteWithStartTime:(uint64_t)start endTime:(uint64_t)end error:(NSError *)error;
- (void)didScheduleWithStartTime:(uint64_t)start endTime:(uint64_t)end error:(NSError *)error;
@end

@interface _MTLCommandEncoder : _MTLObjectWithLabel
- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
- (void)endEncoding;
@end

@interface _MTLComputePipelineState : _MTLAllocation
- (instancetype)initWithDevice:(id<MTLDevice>)device pipelineStateDescriptor:(MTLComputePipelineDescriptor *)desc;
@end

@interface _MTLRenderPipelineState : _MTLAllocation
- (instancetype)initWithDevice:(id<MTLDevice>)device pipelineStateDescriptor:(MTLRenderPipelineDescriptor *)desc;
@end

@interface _MTLSamplerState : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)device samplerDescriptor:(MTLSamplerDescriptor *)desc;
@end

@interface _MTLDepthStencilState : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)device depthStencilDescriptor:(MTLDepthStencilDescriptor *)desc;
@end

@interface _MTLFence : _MTLObjectWithLabel
@end

@interface _MTLHeap : _MTLAllocation
@end

// ---- PhxMTLDriver Plugin Classes ----------------------------------------------------------------

@interface PhxMTLPluginDevice : _MTLDevice <MTLDevice>
+ (nullable instancetype)createStandaloneDevice;
- (nullable instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

#endif // PHX_MTL_DRIVER_H
