// A variable is known from the end of its declarator on, so also in its own initializer (#44). Linux 6.12 reads
// unaligned values like this. main returns the number of the failed check.
#define get_unaligned(type, ptr) ({ const struct { type x; } __attribute__((packed)) *__pptr = (typeof(__pptr))(ptr); __pptr->x; })

static int data[2] = {5, 6};
static const int seven = 7;

static int first(void *p) { int *q = (typeof(q))p; return *q; }
static unsigned read32(const void *p) { return get_unaligned(unsigned, p); }

// Its own name hides an outer variable, whose type is another one
static int hides(void) { char q = 1; { int q = (typeof(q))300; return q + sizeof(typeof(q)); } return q; }

// What is known about such a value still has to be used
static int known(void) {
    int n = sizeof(n);
    int *p = (typeof(p))&data[1];
    if (n != 4) { extern void not_linked(void); not_linked(); }
    return *p + n;
}

int main(void) {
    const unsigned char bytes[] = {9, 0x78, 0x56, 0x34, 0x12, 0xcd, 0xab};
    int a = 3, *b = (typeof(b))&a, c = (typeof(c))4;
    if (first(data) != 5) return 1;
    if (read32(bytes + 1) != 0x12345678u) return 2;
    if (get_unaligned(unsigned short, bytes + 5) != 0xabcd) return 3;
    if (hides() != 304) return 4;
    if (known() != 10) return 5;
    if (*b + c != 7) return 6;
    const int *s = (typeof(s))&seven;
    if (*s != 7) return 7;
    return 0;
}
