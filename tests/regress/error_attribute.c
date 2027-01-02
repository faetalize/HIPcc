// Functions with the attribute error have no definition: what is left of a call to one is a trap, or nothing if it is declared in a block, but not a symbol.
extern void __attribute__((error("bad size"))) bad_size(void);
extern __attribute__((__error__("bad mask"))) int bad_mask(int, ...);
__attribute__((error("a"), noreturn)) void both(void);
static inline long low_bit(unsigned long m) { if ((m | (m - 1)) & ((m | (m - 1)) + 1)) bad_mask(1); return m & -m; }
static int check(unsigned n) { switch (n) { case 1: return 8; case 2: return 16; default: bad_size(); } return bad_mask(2) + 1; }
static void unused(void) { both(); }
// Linux declares them where it checks something (compiletime_assert)
#define ASSERT(c, n) do { __attribute__((__noreturn__)) extern void failed_##n(void) __attribute__((__error__("failed: " #c))); if (!(c)) failed_##n(); } while (0)
// gcc knows that this value is constant, once the function is in its caller. HIPcc may not: that is no reason to stop a correct program
static __attribute__((noinline)) int times(int x, const int factor) { ASSERT(__builtin_constant_p(factor), 3); return x * factor; }
static inline __attribute__((always_inline)) int positive(int x) { ASSERT(x > 0, 1); return x; }
static unsigned total(const unsigned char *p, int n) { unsigned t = 0; for (int i = 0; i < n; i++) t += p[i]; ASSERT(t < 256, 2); return t; }
int main(void) {
    volatile unsigned long m = 0xF0;
    if (low_bit(m) != 0x10) return 1;
    if (check(2) != 16) return 2;
    if (positive(m) + positive(m + 1) != 0x1E1) return 3;
    if (total((const unsigned char[]){ 1, 2, 3 }, 3) != 6) return 4;
    if (times(m, 2) != 0x1E0) return 5;
    return 0;
}
