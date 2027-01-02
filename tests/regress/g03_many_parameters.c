// Types of functions with more than 8 parameters
typedef struct { long a, b, c; } big_t;
typedef int (*ten_t)(int a, char b, short c, long d, unsigned e, const char *f, double g, int h, big_t i, int j);
typedef long (*callbacks_t)(int a, int b, int c, int d, int e, int f, int g, int h, int (*i)(int, int), int j[4], const int k, unsigned char l);
typedef int (*variadic_t)(int a, int b, int c, int d, int e, int f, int g, int h, int i, ...);
struct table {
    ten_t ten;
    int (*nine)(int, int, int, int, int, int, int, int, float i);
    callbacks_t callbacks;
};
extern int (*nobody)(int a, int b, int c, int d, int e, int f, int g, int h, char i);

static int ten(int a, char b, short c, long d, unsigned e, const char *f, double g, int h, big_t i, int j) { return a + b + c + (int)d + (int)e + f[1] + (int)(g * 2) + h + (int)(i.a + i.b * 10 + i.c * 100) + j * 1000; }
static int nine(int a, int b, int c, int d, int e, int f, int g, int h, float i) { return a + b + c + d + e + f + g + h + (int)(i * 4); }
static int add(int a, int b) { return a + b; }
static long callbacks(int a, int b, int c, int d, int e, int f, int g, int h, int (*i)(int, int), int j[4], const int k, unsigned char l) { return i(a + b + c + d + e + f + g + h, j[3]) + k + l; }
static int variadic(int a, int b, int c, int d, int e, int f, int g, int h, int i, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, i);
    int last = __builtin_va_arg(ap, int);
    double d1 = __builtin_va_arg(ap, double);
    __builtin_va_end(ap);
    return a + b + c + d + e + f + g + h + i + last + (int)d1;
}

int main(void) {
    struct table t = {ten, nine, callbacks};
    variadic_t v = variadic;
    big_t big = {1, 2, 3};
    int four[4] = {0, 0, 0, 7};
    if (t.ten(1, 2, 3, 4, 5, "ab", 2.5, 6, big, 7) != 1 + 2 + 3 + 4 + 5 + 'b' + 5 + 6 + 321 + 7000) return 1;
    if (t.nine(1, 1, 1, 1, 1, 1, 1, 1, 2) != 16) return 2; // the 2 becomes a float
    if (t.callbacks(1, 1, 1, 1, 1, 1, 1, 1, add, four, 100, 257) != 116) return 3; // the 257 becomes a 1
    if (v(1, 1, 1, 1, 1, 1, 1, 1, 1, 10, 2.5) != 21) return 4;
    return 0;
}
