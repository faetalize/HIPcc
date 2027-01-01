// A file with inline asm: functions that have asm are skipped by the x86 lowering and return early in its warp, as
// do dead ones. That return must not disturb the warps that go on.
int add(int a, int b) { int r; asm volatile("addl %2, %0" : "=r"(r) : "0"(a), "r"(b)); return r; }
int twice(int x) { return x * 2; }
int sub(int a, int b) { int r; asm volatile("subl %2, %0" : "=r"(r) : "0"(a), "r"(b)); return r; }
int main(void) {
    if (add(20, 22) != 42) return 1;
    if (twice(add(1, 2)) != 6) return 2;
    if (sub(50, add(0, 8)) != 42) return 3;
    return 0;
}
