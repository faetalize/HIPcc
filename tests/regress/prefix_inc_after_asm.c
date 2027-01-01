// Prefix ++ and -- on locals of types that need a cast, in a file with inline asm (kernel parse path),
// and with -mcmodel=kernel. regress.sh also compiles this file with HIP_CC_LARGE_FILE=1.
typedef unsigned char u8;
typedef short i16;
typedef unsigned short u16;
char inc_char(char c) { ++c; asm volatile("" ::: "memory"); return c; }
u8 inc_u8(u8 c) { ++c; asm volatile("" ::: "memory"); return c; }
i16 inc_i16(i16 c) { ++c; asm volatile("" ::: "memory"); return c; }
u16 inc_u16(u16 c) { ++c; asm volatile("" ::: "memory"); return c; }
char dec_char(char c) { --c; asm volatile("" ::: "memory"); return c; }
int *inc_ptr(int *p) { ++p; asm volatile("" ::: "memory"); return p; }
void inc_locals(void) { char c = 1; short s = 2; unsigned char u = 255; ++c; --s; ++u; if (c != 2 || s != 1 || u != 0) __builtin_trap(); }
int main(void) {
    int a[2];
    if (inc_char(127) != -128 || inc_char(-1) != 0) return 1;
    if (inc_u8(255) != 0 || inc_u8(41) != 42) return 2;
    if (inc_i16(32767) != -32768 || inc_u16(65535) != 0 || inc_u16(9) != 10) return 3;
    if (dec_char(0) != -1 || dec_char(-128) != 127) return 4;
    if (inc_ptr(a) != a + 1 || inc_ptr(a + 1) != a + 2) return 5;
    inc_locals();
    return 0;
}
