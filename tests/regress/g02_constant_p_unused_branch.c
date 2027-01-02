// A call in a branch of `?:` that is not taken does not keep an expression from being constant, also if the `?:` is only
// a part of it. net/ipv6/seg6_local.c of Linux has an array whose size is computed like this.
static inline __attribute__((const)) int slow(unsigned long n) { return n < 2 ? 1 : 64 - __builtin_clzll(n); }
static int calls;
int counts(int x) { calls++; return x; }
#define ilog2(n) (__builtin_constant_p(n) ? ((n) < 2 ? 0 : 63 - __builtin_clzll(n)) : slow(n) - 1)
#define bits_per(n) (__builtin_constant_p(n) ? (((n) == 0 || (n) == 1) ? 1 : ilog2(n) + 1) : slow(n))
#define round_up(n) (__builtin_constant_p(n) ? (((n) == 1) ? 1 : (1UL << (ilog2((n) - 1) + 1))) : 1UL << slow((n) - 1))
#define INDEX(a, b) (((a) << bits_per(1UL << 1) | ((b) & 1UL << 1)) >> 1)

_Static_assert(__builtin_constant_p((1 ? 3 : counts(1)) + 1), "after it");
_Static_assert(__builtin_constant_p(1 + (0 ? counts(1) : 3)), "before it");
_Static_assert(__builtin_constant_p(2 * ((0 && counts(1)) + (1 || counts(2)))), "&& and ||");
_Static_assert(__builtin_constant_p(bits_per(8)), "nested");
_Static_assert(!__builtin_constant_p((1 ? counts(1) : 3) + 1), "the branch that is taken counts");
_Static_assert(!__builtin_constant_p((0 ? 1 : 3) + counts(1)), "and so does everything else");
_Static_assert(!__builtin_constant_p((calls ? 1 : 3) + 1), "and the condition");

static const unsigned char table[round_up(INDEX(3, 2))] = {[INDEX(1, 0)] = 6, [INDEX(3, 2)] = 7};
int main(void) {
    if (sizeof(table) != 8 || table[2] != 6 || table[7] != 7) return 1;
    if (bits_per(8) != 4 || ilog2(bits_per(1UL << 20)) != 4) return 2;
    int n = 20;
    if (bits_per(n) != 5 || calls) return 3;
    return 0;
}
