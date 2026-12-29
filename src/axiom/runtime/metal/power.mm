// Keep the read on the requesting thread. Never cache a thermal decision.
#import <Foundation/Foundation.h>

int axiom_power(bool& low) {
    @autoreleasepool {
        if (@available(macOS 12.0, *)) {
            NSProcessInfo *info = NSProcessInfo.processInfo;
            low = info.isLowPowerModeEnabled;
            return static_cast<int>(info.thermalState);
        }
        return -1;
    }
}
