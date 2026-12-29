// One local scorer per turn. Refuse CPU-preferred layers, even with CPU_AND_NE.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>

static BOOL prefersANE(NSURL *url, MLModelConfiguration *config) {
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    __block BOOL eligible = NO;
    [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:
        ^(MLComputePlan *plan, NSError *error) {
            NSArray *layers = plan.modelStructure.neuralNetwork.layers;
            eligible = !error && layers.count > 0;
            for (MLModelStructureNeuralNetworkLayer *layer in layers) {
                id device = [plan computeDeviceUsageForNeuralNetworkLayer:layer].preferredComputeDevice;
                if (![device isKindOfClass:[MLNeuralEngineComputeDevice class]]) eligible = NO;
            }
            dispatch_semaphore_signal(ready);
        }];
    return dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0 && eligible;
}

static int run(BOOL context, NSURL *url) {
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    if (!prefersANE(url, config)) return 2;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:NULL];
    if (!model) return 3;
    NSUInteger width = context ? 32 : 16;
    NSArray *names = context ? @[@"query", @"data"] : @[@"data"];
    NSArray *shape = @[@(context ? 512 : 4), @1, @(width)];
    for (int attempt = 0; attempt < (context ? 1 : 16); ++attempt) @autoreleasepool {
        NSMutableDictionary *inputs = [NSMutableDictionary dictionary];
        for (NSString *key in names) {
            MLMultiArray *a = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:NULL];
            if (!a) return 4;
            size_t count = fread(a.dataPointer, sizeof(float), a.count, stdin);
            if (!count && feof(stdin)) return 0;
            if (count != a.count) return 4;
            inputs[key] = [MLFeatureValue featureValueWithMultiArray:a];
        }
        MLDictionaryFeatureProvider *features = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:inputs error:NULL];
        if (!features) return 5;
        id<MLFeatureProvider> output = [model predictionFromFeatures:features error:NULL];
        MLMultiArray *scores = [output featureValueForName:@"scores"].multiArrayValue;
        if (scores.count != width) return 6;
        float result[32];
        for (NSUInteger i = 0; i < width; i++) result[i] = scores[i].floatValue;
        struct rusage_info_v4 usage = {0};
        if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage) != 0) return 7;
        if (fwrite(&usage.ri_lifetime_max_phys_footprint, 8, 1, stdout) != 1 ||
            fwrite(result, sizeof(float), width, stdout) != width || fflush(stdout)) return 8;
    }
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 1;
        NSString *kind = [NSString stringWithUTF8String:argv[1]];
        BOOL context = [kind isEqualToString:@"context"];
        if (!context && ![kind isEqualToString:@"draft"]) return 1;
        NSURL *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
        NSURL *url = [dir URLByAppendingPathComponent:[kind stringByAppendingString:@".mlmodelc"]];
        return run(context, url);
    }
}
