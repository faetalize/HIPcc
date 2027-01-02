// With __OPTIMIZE__, glibc's headers put functions with checks in place of these. They need __builtin_va_arg_pack,
// known sizes, and calls that disappear when they can't run. main returns the number of the failed check.
#define _FORTIFY_SOURCE 2
#define _GNU_SOURCE
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <wchar.h>

struct parts { char a[8]; char b[8]; };

static int print(char *to, size_t n, const char *format, ...) {
    va_list v;
    va_start(v, format);
    int r = vsnprintf(to, n, format, v);
    va_end(v);
    return r;
}
static void fill(char *to, size_t n) { memset(to, 'x', n); }

int main(int argc, char **argv) {
    char buf[32], *heap = malloc(64);
    struct parts p;
    wchar_t wide[8];
    (void)argv;

    if (sprintf(buf, "%d %s %.1f", argc + 4, "five", 5.5) != 10 || strcmp(buf, "5 five 5.5")) return 1;
    if (snprintf(buf, sizeof buf, "%s-%ld", "a", 7L) != 3 || strcmp(buf, "a-7")) return 2;
    if (print(buf, sizeof buf, "%c%c%d", 'o', 'k', 1) != 3 || strcmp(buf, "ok1")) return 3;
    strcpy(buf, "abc"); strcat(buf, "def"); strncat(buf, "ghijk", 2);
    if (strcmp(buf, "abcdefgh")) return 4;
    memset(&p, 0, sizeof p);
    strncpy(p.a, "1234567", sizeof p.a); memcpy(p.b, p.a, sizeof p.b); memmove(p.b + 1, p.b, 6);
    if (strcmp(p.b, "1123456")) return 5;
    fill(heap, 63); heap[63] = 0;
    if (strlen(heap) != 63) return 6;
    wcscpy(wide, L"wide"); wmemcpy(wide + 4, L"st", 3);
    if (wcscmp(wide, L"widest")) return 7;

    int fd[2];
    if (pipe(fd) || write(fd[1], "line\n", 5) != 5) return 8;
    struct pollfd ready = {fd[0], POLLIN, 0};
    if (poll(&ready, 1, 1000) != 1) return 9;
    FILE *f = fdopen(fd[0], "r");
    if (!f || !fgets(buf, sizeof buf, f) || strcmp(buf, "line\n")) return 10;
    int null = open("/dev/null", O_RDWR);
    if (null < 0 || read(null, buf, sizeof buf) != 0) return 11;
    if (dprintf(null, "%d\n", 12) != 3 || fprintf(stderr, "%s", "") != 0) return 12;
    if (!getcwd(heap, 64) && !heap) return 13;
    bzero(buf, sizeof buf);
    if (buf[0] || atoi("42") != 42 || strtol("0x10", 0, 16) != 16) return 14;
    free(heap);
    return 0;
}
