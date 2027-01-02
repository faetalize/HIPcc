// A GNU `extern inline` function can have the name of a library function and call that one: with __builtin_, or with another
// name for it. Linux and glibc check sizes this way. main returns the number of the failed check.
#define INLINE extern inline __attribute__((gnu_inline, always_inline))
typedef __SIZE_TYPE__ size_t;

INLINE int memcmp(const void *p, const void *q, size_t n) { return __builtin_memcmp(p, q, n); }
INLINE char *strcpy(char *p, const char *q) { return __builtin_strcpy(p, q); }
INLINE void *memchr(const void *p, int c, size_t n) { return __builtin_memchr(p, c, n); }
INLINE void *memcpy(void *p, const void *q, size_t n) { return __builtin_memcpy(p, q, n); }

extern size_t real_strnlen(const char *, size_t) __asm__("strnlen");
INLINE size_t strnlen(const char *p, size_t n) { return real_strnlen(p, n); }
INLINE size_t strlen(const char *p) { size_t n = strnlen(p, 1000); return n == 1000 ? n : __builtin_strlen(p); }

// Without always_inline, and declared before
extern int strcmp(const char *, const char *);
extern inline __attribute__((gnu_inline)) int strcmp(const char *p, const char *q) { return __builtin_strcmp(p, q); }

int main(int argc, char **argv) {
    char buf[32];
    size_t n = argc + 4;
    (void)argv;
    if (memcmp("hello", "hellx", n) >= 0 || memcmp("hello", "hellx", n - 1) != 0) return 1;
    if (strcpy(buf, "some text") != buf || strcmp(buf, "some text") != 0) return 2;
    if (memchr(buf, 't', n + 4) != buf + 5) return 3;
    if (strnlen(buf, n) != n || strlen(buf) != 9) return 4;
    memcpy(buf, "abcdefgh", n);
    if (strcmp(buf, "abcdetext") != 0) return 5;
    return 0;
}
