// Blocks that are so large that they are split into large parts first, which then split themselves. What leaves such a part
// (break, continue, return, goto, a jump to a computed label) has to arrive, and a variable declared between two parts has to
// be known in both. main returns the number of the failed check.
#define A1(n) x += n; if (x & 1) { y ^= x + n; } else { y += n; x -= 3; } z = z * 3 + (y & 7);
#define A4(n) A1(n) A1(n + 1) A1(n + 2) A1(n + 3)
#define A16(n) A4(n) A4(n + 4) A4(n + 8) A4(n + 12)
#define A64(n) A16(n) A16(n + 16) A16(n + 32) A16(n + 48)
typedef unsigned u;

static u plain(u x, u y, u z) { A64(1) A64(2) A64(3) A64(4) return x ^ y ^ z; }
static u small(u x, u y, u z, u n) { A1(n) *&x = x; return x ^ y ^ z; }

// The same as plain(), one step at a time
static u steps(u x, u y, u z) { for (u k = 1; k <= 4; k++) for (u i = 0; i < 64; i++) { u n = k + i; A1(n) } return x ^ y ^ z; }

static u leaves(u x, int how) {
    u y = 1, z = 2, rounds = 0;
    for (;;) {
        rounds++;
        A64(1)
        if (how == 1 && rounds == 2) break;
        A64(2)
        if (how == 2 && rounds < 3) continue;
        if (how == 2) return 1000 + rounds;
        A64(3)
        if (how == 3) goto out;
        A64(4)
        if (rounds > 5) return 2000 + rounds;
    }
    return 3000 + rounds;
out:
    return 4000 + rounds;
}

static u between(u x) {
    u y = 1, z = 2;
    A64(1)
    u kept = x ^ y ^ z;
    A64(2) A16(9)
    { u kept = 5; A64(3) x += kept; }
    A64(4)
    return kept + (x - x) + (y - y) + (z - z);
}
static u first_part(u x) { u y = 1, z = 2; A64(1) return x ^ y ^ z; }

// One huge statement with small ones around it, and a huge one in that
static u nested(u x, int n) {
    u y = 1, z = 2, r = 0;
    r++;
    while (n-- > 0) {
        r += 10;
        { A64(1) A64(2) if (n == 1) { A64(3) A64(4) r += 100; if (r > 120) break; A16(1) } r += 1000; }
        r += 10000;
    }
    r++;
    return r;
}

static u machine(const unsigned char *pc, u x) {
    static void *const to[] = { &&add, &&twice, &&back, &&stop };
    u y = 1, z = 2, acc = 1, left = 3;
    goto *to[*pc++];
    for (;;) {
    add: { A64(1) acc += 5; A64(2) goto *to[*pc++]; }
    twice: { A64(3) if (acc > 1000) goto *to[3]; acc *= 2; A64(4) goto *to[*pc++]; }
    back: { A16(1) if (--left) { pc -= 3; goto *to[*pc++]; } A64(1) goto *to[*pc++]; }
    }
stop:
    return acc;
}

int main(int argc, char **argv) {
    u s = (u)argc; // 1
    (void)argv;
    if (plain(s, 5, 7) != steps(s, 5, 7)) return 1;
    if (small(s, 5, 7, 3) == 0xFFFFFFFF) return 2;
    if (leaves(s, 1) != 3002) return 3;
    if (leaves(s, 2) != 1003) return 4;
    if (leaves(s, 3) != 4001) return 5;
    if (leaves(s, 0) != 2006) return 6;
    if (between(s) != first_part(s)) return 7;
    if (nested(s, 3) != 1 + 11010 + 10 + 100 + 1) return 8;
    // add, twice and back, three times: 1 -> 12 -> 34 -> 78
    if (machine((const unsigned char[]){ 0, 1, 2, 3 }, s) != 78) return 9;
    return 0;
}
