// A single bounded batch on stdin. Release all framework memory before model load.
#import <Foundation/Foundation.h>
#import <NaturalLanguage/NaturalLanguage.h>

int main(void) {
    @autoreleasepool {
        NLEmbedding *model = [NLEmbedding sentenceEmbeddingForLanguage:NLLanguageEnglish revision:1];
        if (model.dimension != 512) return 1;
        float vector[512];
        char line[386];  // up to 384 ASCII characters, newline, NUL
        unsigned count = 0;
        while (fgets(line, sizeof(line), stdin)) {
            size_t n = strlen(line);
            if (++count > 33 || n < 2 || line[n-1] != '\n') return 1;
            line[n-1] = 0;
            NSString *text = [NSString stringWithCString:line encoding:NSASCIIStringEncoding];
            if (!text || ![model getVector:vector forString:text]) return 1;
            if (fwrite(vector, sizeof(float), 512, stdout) != 512) return 1;
        }
        return count && feof(stdin) ? 0 : 1;
    }
}
