// SPDX-License-Identifier: MIT
// Standard Apple XNU kernel extension kmod_info descriptor for com.phxmetal.PhxDisplay.
#include <mach/mach_types.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);

__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t  *_antimain = 0;
__private_extern__ int                _kext_apple_cc = __APPLE_CC__;

KMOD_EXPLICIT_DECL(com.phxmetal.PhxDisplay, "1.0.0", _start, _stop)
