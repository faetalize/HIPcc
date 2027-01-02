// The value of a `static const` number can be used in the initializer of another one. GCC and clang allow that, and
// drivers/net/netkit.c of Linux does it.
typedef unsigned long long u64;
static const u64 high = 1ull << 40;
static const u64 both = high | 2;
static const u64 table[] = {both, high + 1, [3] = ~both};
static const struct { int a; double d; } record = {(int)(both >> 40), 1.0 + (double)high};
const signed char narrow = 300;          // 44
int from_narrow = narrow * 2;
static const double third = 1.0 / 4;
static const float half = third * 2;
static const int *const address = &((const int[]){7, 8})[1];
static const u64 *const to_high = &high; // its address still works

enum { LATER = 5 };
static const int before = LATER;
static int shadows(void) {
    enum { LATER = 9 };
    static const int inner = before + LATER; // `before` keeps the 5 from where it was declared
    static const int first = LATER;
    { enum { LATER = 1 }; static const int second = first * 10 + LATER; return inner * 100 + second; }
}
static u64 in_function(void) {
    static const u64 a = 1ull << 33, b = a | high;
    static const u64 c = b | 4;
    static const int negative = -3;
    static const long wide = negative;
    static const float f = half + 1;
    return c + (wide == -3) + (f == 1.5f);
}
int main(void) {
    if (both != ((1ull << 40) | 2)) return 1;
    if (table[0] != both || table[1] != high + 1 || table[2] != 0 || table[3] != ~both) return 2;
    if (record.a != 1 || record.d != 1099511627777.0) return 3;
    if (from_narrow != 88) return 4;
    if (half != 0.5f) return 5;
    if (*address != 8 || *to_high != high) return 6;
    if (shadows() != 1491) return 7;
    if (in_function() != ((1ull << 40) | (1ull << 33) | 4) + 2) return 8;
    return 0;
}
