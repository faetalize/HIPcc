#include "compiler_api.hpp"
#include "frontend_api.hpp"
#include "host_gpu_lock.hpp"
#include "host_vfs.hpp"
#include "host_x86_as.hpp"
#include <chrono>
#include <condition_variable>
#include <deque>
#include <list>
#include <functional>
#include <map>
#include <set>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <mutex>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <errno.h>
#include "gpu_linker.hpp"
#include "host_options.hpp"
#include "host_elf_text.hpp"

static std::string resolve_builtin_inc() {
    if (const char* env_inc = getenv("HIP_CC_INCLUDE_DIR")) {
        if (env_inc[0] && std::filesystem::is_directory(env_inc)) return env_inc;
    }
    char exe[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        std::filesystem::path dir = std::filesystem::path(exe).parent_path();
        std::error_code ec;
        if (std::filesystem::is_directory(dir / ".." / "include", ec)) {
            return std::filesystem::weakly_canonical(dir / ".." / "include", ec).string();
        }
        if (std::filesystem::is_directory(dir / "include", ec)) {
            return (dir / "include").string();
        }
    }
    return "include";
}

// Commands for one file each that differ in little can run as one batch, see run_units(). What a file then has
// for itself:
struct UnitOpts {
    std::string out_file, dep_file;
    std::vector<std::string> dep_targets;
    bool deps = false, deps_user = false, deps_phony = false;
    uint32_t compile_flags = CF_NONE;
    VfsUnit vfs;
};

struct CliOpts {
    std::vector<UnitOpts> units;                 // one for each input, or none
    std::function<void(uint32_t, bool)> unit_done; // called with an index and whether its object is written
    bool    may_set_aside = true; // units that need larger tables than the others may be left out
    size_t* set_aside = nullptr;  // gets how many were
    std::function<void(uint32_t)> unit_aside, unit_again; // called with the index of a unit that was left out, and of one that has to be compiled again through no fault of its own
    std::vector<std::string> inputs;
    std::vector<std::string> link_args; // objects, libraries and linker options, in command line order
    std::vector<std::string> inc_dirs;
    std::vector<std::string> quote_dirs, system_dirs, after_dirs; // -iquote, -isystem, -idirafter
    std::vector<std::string> defines; // the text of each -D, and "-UNAME" for each -U, in order
    std::vector<std::string> force_includes;
    std::vector<std::string> dep_targets; // -MT and -MQ
    std::string dep_file;                 // -MF
    std::vector<std::pair<std::string, std::string>> prefix_maps; // -fmacro-prefix-map
    LangOpts lang;
    std::string out_file;
    std::string out_dir;
    std::string emit_archive;
    std::string builtin_inc = resolve_builtin_inc();
    uint32_t batch_size = 96;
    bool profile = false;
    bool compile_only = false;
    bool asm_out = false;     // -S
    bool nostdinc = false;
    bool preprocess = false;  // -E
    std::vector<std::pair<std::string, bool>> asm_inputs; // assembly files, and whether to preprocess them
    std::vector<std::string>* asm_text = nullptr; // with `preprocess`: the files are assembly, and their text goes here
    bool no_markers = false;  // -P
    bool dump_macros = false; // -dM
    bool deps = false;        // -MD, -MMD, -M or -MM
    bool deps_only = false;   // -M or -MM
    bool deps_user = false;   // -MMD or -MM: without system headers
    bool deps_phony = false;  // -MP
    bool show_help = false;
    std::string answer;                // to a question such as --version: printed instead of compiling
    std::string error;
    std::vector<std::string> warnings; // for options that hip-cc leaves out
    bool warnings_are_errors = false;  // -Werror
    uint32_t compile_flags = CF_NONE;
};

static inline std::string fast_stem(const std::string& p) {
    size_t slash = p.find_last_of('/');
    size_t start = (slash == std::string::npos) ? 0 : (slash + 1);
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && dot > start) {
        return p.substr(start, dot - start);
    }
    return p.substr(start);
}

static inline void make_obj_names(
    const std::string& src, const std::string& out_dir,
    uint32_t idx, bool has_dup_stem,
    std::string& out_full, std::string& out_rel)
{
    std::string stem = fast_stem(src);
    if (has_dup_stem) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%04u_", idx);
        out_rel = std::string(buf) + stem + ".o";
    } else {
        out_rel = stem + ".o";
    }
    if (!out_dir.empty()) {
        out_full.reserve(out_dir.size() + 1 + out_rel.size());
        out_full = out_dir;
        if (out_full.back() != '/') out_full.push_back('/');
        out_full.append(out_rel);
    } else {
        size_t slash = src.find_last_of('/');
        size_t dot = src.find_last_of('.');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
            out_full = src.substr(0, dot) + ".o";
        } else {
            out_full = src + ".o";
        }
    }
}

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: hip-cc [options] file1.c [file2.c file3.s file4.S ...] [@filelist.txt]\n"
        "\n"
        "Common options:\n"
        "  -o <file>              Output executable (or object file with -c)\n"
        "  -c                     Compile to .o object file(s) without linking\n"
        "  -S                     Compile to assembly, with the code as bytes\n"
        "  --outdir <dir>         Write compiled .o files into <dir>\n"
        "  --emit-archive <a.a>   Write compiled objects directly to a GNU ar archive\n"
        "  -I<dir>, -isystem <d>  Add header search path\n"
        "  -O1                    Remove unused code and copy functions into their callers\n"
        "  -D<name[=val]>         Define preprocessor macro\n"
        "  -U<name>               Undefine preprocessor macro\n"
        "  -include <header>      Force-include header before compilation\n"
        "  -E [-P] [-dM]          Only preprocess, to stdout or the -o file (-dM: list the macros)\n"
        "  -MD, -MMD, -M, -MM     Write make dependencies (with -MF, -MT, -MQ, -MP)\n"
        "  -l<lib>, -L<dir>       Pass library / search path to linker\n"
        "  --profile              Print per-stage GPU pipeline timings\n"
        "  -h, --help             Show this help message\n"
        "\n"
        "Advanced & daemon options:\n"
        "  --batch-size <N>       Max translation units per GPU wave (default: 96)\n"
        "  --daemon               Run persistent GPU compiler daemon\n"
        "  --client               Compile via resident daemon (or set HIP_CC_DAEMON=1)\n"
        "  --daemon-stop          Stop running daemon\n"
        "  --daemon-sock <path>   Custom Unix socket path for daemon\n"
    );
}

static bool has_suffix(const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static std::string macro_name(const std::string& define) { return define.substr(0, Predefines::name_len(define)); }
static bool defines_kernel(const CliOpts& o) {
    return std::any_of(o.defines.begin(), o.defines.end(), [](const std::string& d) { return macro_name(d) == "__KERNEL__"; });
}

// Returns false for an unknown standard.
static bool parse_std(const std::string& v, LangOpts& l) {
    static const struct { const char* name; long version; } known[] = {
        {"89", 0}, {"90", 0}, {"99", 199901}, {"9x", 199901}, {"11", 201112}, {"1x", 201112},
        {"17", 201710}, {"18", 201710}, {"23", 202311}, {"2x", 202311}, {"2y", 202500}};
    static const struct { const char* name; long version; } iso[] = {
        {"1990", 0}, {"199409", 199409}, {"1999", 199901}, {"199x", 199901}, {"2011", 201112}, {"2017", 201710}, {"2018", 201710}, {"2024", 202311}};
    if (v.rfind("gnu", 0) == 0) { for (auto& k : known) if (v.substr(3) == k.name) { l.version = k.version; l.strict = false; return true; } }
    else if (v.rfind("iso9899:", 0) == 0) { for (auto& k : iso) if (v.substr(8) == k.name) { l.version = k.version; l.strict = l.trigraphs = true; return true; } }
    else if (v[0] == 'c') { for (auto& k : known) if (v.substr(1) == k.name) { l.version = k.version; l.strict = true; l.trigraphs = k.version < 202311; return true; } }
    return false;
}

static bool parse_cli_opts(int argc, char** argv, CliOpts& opt, bool print_warnings = true) {
    std::string lang; // of the files after -x
    std::string c_error; // an option that is only a problem if there is a C file
    // -Wp,-MMD,file and -Xpreprocessor hand over options to the preprocessor, where -MD and -MMD take a file name.
    std::vector<std::string> split;
    std::vector<char*> args;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "-Wp,", 4) == 0) {
            std::vector<std::string> part{""};
            for (const char* c = argv[i] + 4; *c; c++) if (*c == ',') part.emplace_back(); else part.back() += *c;
            for (size_t k = 0; k < part.size(); k++) {
                split.push_back(part[k]);
                if ((part[k] == "-MD" || part[k] == "-MMD") && k + 1 < part.size()) { split.push_back("-MF"); split.push_back(part[++k]); }
            }
        } else if (strcmp(argv[i], "-Xpreprocessor") != 0) split.push_back(argv[i]);
    }
    for (auto& a : split) args.push_back(&a[0]);
    argc = (int)args.size();
    argv = args.data();
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { opt.show_help = true; return false; }
        if (a == "--client" || a == "--daemon" || a == "--daemon-stop") continue;
        if (a == "--daemon-sock" && i + 1 < argc) { i++; continue; }
        if (a == "-c") { opt.compile_only = true; }
        else if (a == "-S") { opt.asm_out = true; }
        else if (a == "--version") { opt.answer = "hip-cc (HIPcc) 13.3.0\n"; return false; }
        else if (a == "-dumpversion" || a == "-dumpfullversion") { opt.answer = "13.3.0\n"; return false; }
        else if (a == "-dumpmachine") { opt.answer = "x86_64-pc-linux-gnu\n"; return false; }
        else if (a == "-print-file-name=include") { opt.answer = opt.builtin_inc + "\n"; return false; }
        else if (a.rfind("-print-file-name=", 0) == 0) { opt.answer = a.substr(17) + "\n"; return false; } // as gcc does for a file it doesn't have
        else if (a == "-nostdinc") { opt.nostdinc = true; }
        else if (a == "-o" && i + 1 < argc) { opt.out_file = argv[++i]; }
        else if (a == "--outdir" && i + 1 < argc) { opt.out_dir = argv[++i]; }
        else if (a == "--emit-archive" && i + 1 < argc) { opt.emit_archive = argv[++i]; }
        else if (a == "--batch-size" && i + 1 < argc) { opt.batch_size = (uint32_t)atoi(argv[++i]); if (opt.batch_size < 1) opt.batch_size = 1; }
        else if (a == "--profile") { opt.profile = true; }
        else if (a == "-I" && i + 1 < argc) { opt.inc_dirs.push_back(argv[++i]); }
        else if (a.rfind("-I", 0) == 0) { opt.inc_dirs.push_back(a.substr(2)); }
        else if (a == "-isystem" && i + 1 < argc) { opt.system_dirs.push_back(argv[++i]); }
        else if (a.rfind("-isystem", 0) == 0) { opt.system_dirs.push_back(a.substr(8)); }
        else if (a == "-iquote" && i + 1 < argc) { opt.quote_dirs.push_back(argv[++i]); }
        else if (a.rfind("-iquote", 0) == 0) { opt.quote_dirs.push_back(a.substr(7)); }
        else if (a == "-idirafter" && i + 1 < argc) { opt.after_dirs.push_back(argv[++i]); }
        else if (a.rfind("-idirafter", 0) == 0) { opt.after_dirs.push_back(a.substr(10)); }
        else if (a == "-D" || a == "-U") {
            if (i + 1 >= argc) { opt.error = "macro name missing after '" + a + "'"; return false; }
            opt.defines.push_back((a == "-U" ? a : "") + argv[++i]);
        }
        else if (a.rfind("-D", 0) == 0) { opt.defines.push_back(a.substr(2)); }
        else if (a.rfind("-U", 0) == 0) { opt.defines.push_back(a); }
        else if (a == "-E") { opt.preprocess = true; }
        else if (a == "-P") { opt.no_markers = true; }
        else if (a == "-dM") { opt.dump_macros = true; }
        else if (a == "-MD" || a == "-MMD" || a == "-M" || a == "-MM") {
            opt.deps = true;
            if (a == "-MMD" || a == "-MM") opt.deps_user = true;
            if (a == "-M" || a == "-MM") opt.deps_only = true;
        }
        else if (a == "-MP") { opt.deps_phony = true; }
        else if (a == "-MF" && i + 1 < argc) { opt.dep_file = argv[++i]; }
        else if (a.rfind("-MF", 0) == 0) { opt.dep_file = a.substr(3); }
        else if ((a == "-MT" || a == "-MQ") && i + 1 < argc) { opt.dep_targets.push_back(argv[++i]); }
        else if (a.rfind("-MT", 0) == 0 || a.rfind("-MQ", 0) == 0) { opt.dep_targets.push_back(a.substr(3)); }
        else if ((a == "-include" || a == "-imacros") && i + 1 < argc) { opt.force_includes.push_back(argv[++i]); }
        else if (a == "-mcmodel=kernel") { opt.compile_flags |= CF_KERNEL_MODEL; opt.lang.pic = opt.lang.pie = 0; }
        else if (a == "-fno-PIE" || a == "-fno-pie") { opt.compile_flags |= CF_KERNEL_MODEL; opt.lang.pic = opt.lang.pie = 0; }
        else if (a == "-fno-PIC" || a == "-fno-pic") { opt.lang.pic = opt.lang.pie = 0; }
        else if (a == "-fPIC" || a == "-fpic") { opt.lang.pic = a == "-fPIC" ? 2 : 1; opt.lang.pie = 0; }
        else if (a == "-fPIE" || a == "-fpie") { opt.lang.pic = opt.lang.pie = a == "-fPIE" ? 2 : 1; }
        else if (a == "-ffreestanding" || a == "-fno-hosted") { opt.lang.freestanding = true; }
        else if (a == "-fhosted" || a == "-fno-freestanding") { opt.lang.freestanding = false; }
        else if (a.rfind("-O", 0) == 0) { // the last one counts
            const std::string level = a.substr(2);
            const bool number = !level.empty() && level.find_first_not_of("0123456789") == std::string::npos;
            if (!number && !level.empty() && level != "g" && level != "s" && level != "z" && level != "fast") { opt.error = "'" + a + "' is not an optimization level"; return false; }
            const bool none = number && level.find_first_not_of('0') == std::string::npos;
            const bool rewrite = level == "fast" || (number && !none && level != "1");
            opt.lang.small = level == "s" || level == "z";
            opt.compile_flags = (opt.compile_flags & ~(CF_OPTIMIZE | CF_REWRITE)) | (none ? 0u : rewrite ? CF_OPTIMIZE | CF_REWRITE : (uint32_t)CF_OPTIMIZE);
        }
        else if (a == "-trigraphs") { opt.lang.trigraphs = true; }
        else if (a == "-mno-sse" || a == "-mno-sse2") { opt.compile_flags |= CF_NO_SSE; }
        else if (a == "-funsigned-char" || a == "-fno-signed-char") { opt.compile_flags |= CF_UNSIGNED_CHAR; }
        else if (a == "-fsigned-char" || a == "-fno-unsigned-char") { opt.compile_flags &= ~CF_UNSIGNED_CHAR; }
        else if (a == "-fshort-wchar") { opt.compile_flags |= CF_SHORT_WCHAR; }
        else if (a == "-fno-short-wchar") { opt.compile_flags &= ~CF_SHORT_WCHAR; }
        else if (a == "-ansi") { parse_std("c90", opt.lang); }
        else if (a.rfind("-std=", 0) == 0) {
            if (!parse_std(a.substr(5), opt.lang)) { opt.error = "unrecognized command-line option '" + a + "'"; return false; }
        }
        else if ((a == "-l" || a == "-L") && i + 1 < argc) { opt.link_args.push_back(a + argv[++i]); }
        else if ((a == "-Xlinker" || a == "-z" || a == "-u" || a == "-e") && i + 1 < argc) { opt.link_args.push_back(a); opt.link_args.push_back(argv[++i]); }
        else if (a.rfind("-l", 0) == 0 || a.rfind("-L", 0) == 0 || a.rfind("-Wl,", 0) == 0 ||
                 a == "-pthread" || a == "-static" || a == "-shared" || a == "-rdynamic" || a == "-pie" || a == "-no-pie" || a == "-static-pie" ||
                 a == "-s" || a == "-nostdlib" || a == "-nostartfiles" || a == "-nodefaultlibs") {
            opt.link_args.push_back(a);
        }
        else if (a.rfind("-x", 0) == 0 && (a.size() > 2 || i + 1 < argc)) {
            const std::string l = a.size() > 2 ? a.substr(2) : argv[++i];
            if (l != "c" && l != "none" && l != "assembler" && l != "assembler-with-cpp") { opt.error = "language " + l + " not supported"; return false; }
            lang = l == "none" ? "" : l;
        }
        else if (a == "-") { opt.inputs.push_back(a); }
        else if (a.size() > 1 && a[0] == '@') {
            std::ifstream ifs(a.substr(1));
            std::string line;
            while (std::getline(ifs, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) opt.inputs.push_back(line);
            }
        } else if (a.rfind("-Wa,", 0) == 0) {
            // For the assembler. Scripts ask it for its version, and take the syntax to be that of GNU as from the answer.
            if (a == "-Wa,--version" || a == "-Wa,-version") { opt.answer = "GNU assembler (HIPcc) 2.42\n"; return false; }
            for (size_t p = 4, q; p < a.size(); p = q + 1) {
                q = std::min(a.find(',', p), a.size());
                const std::string w = a.substr(p, q - p);
                if (w == "--32") { opt.lang.m32 = true; continue; }
                if (w == "--64" || w == "--fatal-warnings" || w == "--no-warn" || w == "-W" || w == "--noexecstack" || w == "-O0" || w == "-O1" || w == "-O2" || w == "-Os" ||
                    w == "-march=generic64" || w.rfind("-mx86-used-note=", 0) == 0 || w == "-mrelax-relocations=no" || w == "--strip-local-absolute") continue;
                if (w.rfind("-g", 0) == 0) continue; // debug information, which hip-cc has none of
                opt.error = "assembler option '" + w + "' is not supported";
                return false;
            }
        } else if (a == "-Wno-implicit-function-declaration" || a == "-Wno-error=implicit-function-declaration" || a == "-Wno-implicit" || a == "-fpermissive") {
            opt.compile_flags |= CF_IMPLICIT_FUNC; // an error otherwise, as in GCC 14
        } else if (a.rfind("-fmacro-prefix-map=", 0) == 0 || a.rfind("-ffile-prefix-map=", 0) == 0) {
            const std::string v = a.substr(a.find('=') + 1);
            const size_t eq = v.rfind('=');
            if (eq == std::string::npos) { opt.error = "'=' is missing in '" + a + "'"; return false; }
            opt.prefix_maps.emplace_back(v.substr(0, eq), v.substr(eq + 1));
        } else if (a.rfind("-f", 0) == 0 || a.rfind("-m", 0) == 0) {
            if (a == "-m64" || a == "-m32" || a == "-m16") opt.lang.m32 = a != "-m64";
            switch (classify_option(a)) {
            case OptionKind::HARMLESS: break;
            case OptionKind::UNPROTECTED: opt.warnings.push_back("'" + a + "' is not supported and has no effect"); break;
            case OptionKind::UNSUPPORTED: if (c_error.empty()) c_error = "'" + a + "' is not supported"; break;
            case OptionKind::UNKNOWN: opt.error = "unrecognized command-line option '" + a + "'"; return false;
            }
        } else if (a == "-pg" || a == "-p" || a == "--coverage") {
            opt.error = "'" + a + "' is not supported";
            return false;
        } else if (a == "-Werror") {
            opt.warnings_are_errors = true;
        } else if (a == "--param" && i + 1 < argc) {
            i++;
        } else if (a[0] == '-') {
            // About warnings, optimization, debug information or gcc's own messages.
            static const char* const ok[] = {"-W", "-g", "-w", "-pipe", "-pedantic", "-v", "-Q", "-save-temps", "--param=", "-ftime-report", "-undef", "-B", "--sysroot=/", "-nostdlibinc", "-C", "-H"};
            bool known = false;
            for (const char* o : ok) known |= a.rfind(o, 0) == 0;
            if (!known) { opt.error = "unrecognized command-line option '" + a + "'"; return false; }
        } else if (has_suffix(a, ".o") || has_suffix(a, ".a") || has_suffix(a, ".so") || a.find(".so.") != std::string::npos) {
            opt.link_args.push_back(a);
        } else {
            if (lang.rfind("assembler", 0) == 0 || (lang.empty() && (has_suffix(a, ".s") || has_suffix(a, ".S")))) {
                opt.asm_inputs.emplace_back(a, lang.empty() ? has_suffix(a, ".S") : lang != "assembler");
                continue;
            }
            for (const char* suf : {".cc", ".cpp", ".cxx", ".C", ".m"})
                if (has_suffix(a, suf)) { opt.error = a + ": not a C file"; return false; }
            opt.inputs.push_back(a);
        }
    }
    if (opt.inputs.empty()) opt.warnings.clear(); // they are about compiled code
    else if (!c_error.empty()) { opt.error = c_error; return false; }
    if (opt.warnings_are_errors && !opt.warnings.empty()) { opt.error = opt.warnings[0] + " [-Werror]"; return false; }
    if (print_warnings) for (const auto& w : opt.warnings) fprintf(stderr, "hip-cc: warning: %s\n", w.c_str());
    if (opt.lang.version < 199901) opt.compile_flags |= CF_IMPLICIT_FUNC;
    if ((opt.compile_flags & CF_KERNEL_MODEL) && opt.lang.pic) opt.compile_flags |= CF_KERNEL_PIC;
    opt.lang.unsigned_char = (opt.compile_flags & CF_UNSIGNED_CHAR) != 0;
    opt.lang.short_wchar = (opt.compile_flags & CF_SHORT_WCHAR) != 0;
    opt.lang.optimize = (opt.compile_flags & CF_OPTIMIZE) != 0 && defines_kernel(opt);
    return !opt.inputs.empty() || !opt.asm_inputs.empty() || (!opt.link_args.empty() && !opt.compile_only); // `hip-cc a.o b.o -o prog` only links
}

// What to print, and the exit code, when parse_cli_opts() says that there is nothing to compile.
static int cli_answer(const CliOpts& opt) {
    if (!opt.error.empty()) fprintf(stderr, "hip-cc: error: %s\n", opt.error.c_str());
    else if (!opt.answer.empty()) fputs(opt.answer.c_str(), stdout);
    else print_usage(opt.show_help ? stdout : stderr);
    return opt.error.empty() && (opt.show_help || !opt.answer.empty()) ? 0 : 1;
}

// ============================================================
// Persistent GPU + Host State for Resident Daemon Mode
// ============================================================
struct DaemonState {
    DaemonVfsCache    vfs_cache;
    // The files of the last commands, and everything that the preprocessor knows about them. Each of the calls for a program with a
    // few sets of options then finds what the last build has left.
    struct Headers { PersistentVfsSlab slab; DaemonVfsSnapshot snap; uint64_t used = 0; };
    Headers  headers[4];
    int      headers_now = 0;
    uint64_t clock = 0;
    TokenStreamSoA    ts[3] = {}; // of the batches in the front end and in the two halves of the back end
    TuDesc*           d_tus = nullptr;
    size_t            d_tus_cap = 0;
    uint8_t*          h_pinned[2] = {nullptr, nullptr};
    size_t            h_pinned_cap = 0;
    size_t            last_big_tus = 0;
    size_t            units_per_batch = 64;
    std::set<std::string> exact_macros; // that -include headers mention: only commands that define these alike are merged

    size_t units() const { const char* e = getenv("HIP_CC_UNITS"); return e ? (size_t)std::max(1, atoi(e)) : units_per_batch; }

    void init_once() {
        hipFree(0);
        // How many merged commands run as one batch. Every batch waits for its slowest files and functions, so larger is faster, up to
        // as many files as k_pp_skeleton_fast reads at a time. With the headers of Linux, three batches need about 24 MB for each file
        // of one, and 7.6 GB for what doesn't depend on the number: the headers, the stacks of the GPU, and some to spare. Above what
        // is there, the driver moves memory around, and everything takes ten times as long.
        const size_t most = (size_t)gpu_dev_info().sm_count * 6u, fixed = 7800ULL << 20;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) units_per_batch = free_b > fixed ? std::clamp<size_t>((free_b - fixed) / (24u << 20), 16u, most) : 16u;
        HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES));
        (void)gpu_dev_info();
        bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
        h_pinned_cap = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
        HIP_CHECK(hipHostMalloc(&h_pinned[0], h_pinned_cap));
        HIP_CHECK(hipHostMalloc(&h_pinned[1], h_pinned_cap));
        // Pre-allocate pinned host upload buffer (64MB) for 24 GB/s VFS H2D!
        vfs_cache.ensure_pinned_upload(64ULL * 1024 * 1024);
        // Pre-warm host VFS thread pool
        global_vfs_pool().parallel_for(16, [](size_t){}, 1);
    }

    void release_big_gpu_pools_if_low_vram(size_t num_tus) {
        if (num_tus < 256 && last_big_tus < 256) return;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) return;
        // Keep VRAM pools 100% hot across repeated runs of the same project!
        // Only release pools if switching between different giant projects (or critically low VRAM < 512 MiB).
        bool same_giant = (num_tus >= 256 && num_tus == last_big_tus);
        bool switching_giant = (num_tus >= 256 && last_big_tus >= 256 && num_tus != last_big_tus && free_b < (12ULL << 30));
        bool critical_low = (!same_giant && num_tus >= 256 && free_b < (4ULL << 30)) ||
                            (!same_giant && free_b < (512ULL << 20)) ||
                            (free_b < (64ULL << 20));
        if (switching_giant || critical_low) release_gpu_pools();
        if (num_tus >= 256) last_big_tus = num_tus;
    }

    static void free_tokens(TokenStreamSoA& t) {
        for (void* d : {(void*)t.d_src, (void*)t.d_kind, (void*)t.d_off, (void*)t.d_len, (void*)t.d_val, (void*)t.d_flags, (void*)t.d_match, (void*)t.d_depth, (void*)t.d_line}) if (d) gpu_free(d);
        t = {};
    }

    void release_gpu_pools() {
        for (TokenStreamSoA& t : ts) free_tokens(t);
        for (Headers& h : headers) { h.snap.invalidate(); h.slab.release(); }
        gpu_release_backend_pool();
        gpu_frontend_release_cache();
        gpu_memory().trim();
    }

    // Other programs need the memory of the card, too: a build of Linux assembles its symbol table in a process of its own
    // while this one waits. The buffers of small projects stay, so that the next command starts faster.
    void release_if_much() {
        size_t free_b = 0, total_b = 0;
        auto much = [&] { return hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < total_b / 2; };
        if (!much()) return;
        release_other_headers();
        gpu_memory().trim();
        if (much()) release_gpu_pools();
    }

    void use_headers(int which) { headers_now = which; gpu_frontend_use_headers(which); }
    // A build of a large program needs the memory, and merged commands never come twice
    void release_other_headers() {
        const int mine = headers_now;
        for (int i = 0; i < (int)std::size(headers); i++) if (i != mine && headers[i].used) {
            use_headers(i);
            gpu_frontend_release_headers();
            headers[i].snap.invalidate(); headers[i].slab.release(); headers[i].used = 0;
        }
        use_headers(mine);
    }
    // Finds the ones of a command that was there before, if none of its files has changed. Else makes room for new ones.
    bool find_headers(const std::string& key) {
        int oldest = 0;
        for (int i = 0; i < (int)std::size(headers); i++) {
            Headers& h = headers[i];
            if (h.snap.valid && h.snap.req_key == key) {
                if (h.snap.validate_disk_unchanged()) { h.used = ++clock; use_headers(i); return true; }
                h.snap.invalidate(); h.used = 0;
            }
            if (h.used < headers[oldest].used) oldest = i;
        }
        headers[oldest].used = ++clock;
        use_headers(oldest);
        return false;
    }

    TuDesc* ensure_d_tus(size_t n) {
        if (n > d_tus_cap) {
            if (d_tus) HIP_CHECK(gpu_free(d_tus));
            HIP_CHECK(gpu_malloc(&d_tus, sizeof(TuDesc) * n));
            d_tus_cap = n;
        }
        return d_tus;
    }
};

struct WriteJob {
    const uint8_t* base_ptr = nullptr;
    std::vector<uint8_t> fallback_buf;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    OutputSink sink;
    bool append_archive = false;
    bool precreated = false;
};

static void write_all_parallel(const WriteJob& j, bool& err) {
    if (!j.sink.archive_path.empty()) {
        size_t n = j.tu_off.size();
        std::vector<const uint8_t*> ptrs(n);
        std::vector<size_t> sizes(n);
        for (size_t i = 0; i < n; i++) {
            ptrs[i] = j.base_ptr + j.tu_off[i];
            sizes[i] = j.tu_size[i];
        }
        if (!write_gnu_ar_archive(j.sink.archive_path, j.sink.rel_names, ptrs, sizes, j.append_archive)) {
            err = true;
        }
        return;
    }

    const bool fast_notrunc = (j.precreated && j.sink.dir_fd >= 0);
    auto write_one = [&](size_t i) -> bool {
        int fd = -1;
        if (fast_notrunc && i < j.sink.rel_names.size()) {
            fd = ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY, 0644);
        }
        if (fd < 0) {
            fd = (j.sink.dir_fd >= 0 && i < j.sink.rel_names.size())
                     ? ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                     : ::open(j.sink.paths[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        if (fd < 0) { fprintf(stderr, "hip-cc: failed to write %s\n", j.sink.paths[i].c_str()); return false; }
        const uint8_t* p = j.base_ptr + j.tu_off[i];
        size_t sz = j.tu_size[i], done = 0;
        while (done < sz) {
            ssize_t w = ::write(fd, p + done, sz - done);
            if (w <= 0) { ::close(fd); return false; }
            done += (size_t)w;
        }
        ::close(fd);
        return true;
    };
    size_t n = j.sink.paths.size();
    if (n <= 2) {
        for (size_t i = 0; i < n; i++) if (!write_one(i)) { err = true; return; }
        return;
    }
    if (fast_notrunc || n < 64) {
        // Pre-created 0-byte files have ZERO O_CREAT/O_TRUNC inode lock contention ->
        // scale cleanly across all 16 pre-warmed threads in global_vfs_pool() (130ms -> ~14ms on 1,891 files!)
        std::atomic<bool> ok{true};
        global_vfs_pool().parallel_for(n, [&](size_t i) {
            if (!write_one(i)) ok.store(false, std::memory_order_relaxed);
        }, 2);
        if (!ok.load()) err = true;
        return;
    }
    // Un-precreated fallback: 4-6 threads avoids directory inode lock contention on overlayfs/ext4
    unsigned nthr = std::thread::hardware_concurrency();
    if (nthr > 6) nthr = 6;
    if (nthr < 2) nthr = 2;
    if (nthr > n) nthr = (unsigned)n;
    std::atomic<size_t> next_i{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> ths;
    ths.reserve(nthr);
    for (unsigned t = 0; t < nthr; t++) {
        ths.emplace_back([&]() {
            while (true) {
                size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                if (!write_one(i)) ok = false;
            }
        });
    }
    for (auto& th : ths) th.join();
    if (!ok.load()) err = true;
}

// ============================================================
// Core Compilation Driver (works identically in Cold-Start AND Daemon Mode!)
// ============================================================
static constexpr int RC_MORE_HEADERS = -1000;
static constexpr uint32_t RC_WITHOUT_DAEMON = 0x44495245u; // the client runs hip-cc itself, see client.c
static constexpr int RC_NOT_ALIKE = -1001; // these units can't be merged; DaemonState::exact_macros has more names now

// Make rules for one file (-MD and its relatives).
static std::string make_rule(const std::vector<std::string>& dep_targets, bool phony, const std::string& target, const std::vector<std::string>& files) {
    auto quote = [](const std::string& s) {
        std::string r;
        for (char c : s) { if (c == ' ' || c == '#') r += '\\'; if (c == '$') r += '$'; r += c; }
        return r;
    };
    std::string r;
    if (dep_targets.empty()) r = quote(target);
    for (const auto& t : dep_targets) r += (r.empty() ? "" : " ") + t;
    r += ":";
    size_t col = r.size();
    for (const auto& f : files) {
        const std::string q = quote(f);
        if (col + q.size() > 74) { r += " \\\n"; col = 0; }
        r += " " + q;
        col += q.size() + 1;
    }
    r += "\n";
    if (phony) for (size_t i = 1; i < files.size(); i++) r += quote(files[i]) + ":\n";
    return r;
}

static bool write_text_file(const std::string& path, const std::string& text) {
    FILE* f = path == "-" ? stdout : fopen(path.c_str(), "w");
    bool ok = f && fwrite(text.data(), 1, text.size(), f) == text.size();
    if (f && f != stdout) ok = fclose(f) == 0 && ok;
    if (!ok) fprintf(stderr, "hip-cc: error: %s: %s\n", path.c_str(), strerror(errno));
    return ok;
}

// `extra` are headers that a previous attempt was missing. Returns RC_MORE_HEADERS after adding some.
// Output files are created before there is anything to write, and an empty or old one would look
// finished to make. If the run ends early, by an error of the GPU or by a signal, they are removed.
struct OutputGuard {
    static inline OutputGuard* of_process = nullptr;
    static inline std::atomic<bool> stop{false};
    const std::vector<std::string>* paths;
    std::vector<char> finished; // merged commands that have been answered: their objects stay
    bool done = false;

    void remove() { // also called from signal handlers
        const std::vector<std::string>* p = paths;
        if (!p) return;
        stop = true;
        // Another thread may be in the middle of creating or writing one, so this looks twice.
        for (int round = 0; round < 2; round++) {
            const struct timespec wait = {0, 3000000};
            nanosleep(&wait, nullptr);
            for (size_t i = 0; i < p->size(); i++) {
                if (i < finished.size() && finished[i]) continue;
                const std::string& f = (*p)[i];
                struct stat st{};
                if (::stat(f.c_str(), &st) == 0 && S_ISREG(st.st_mode)) ::unlink(f.c_str());
            }
        }
        paths = nullptr;
    }
    OutputGuard(const std::vector<std::string>& outputs, bool one_shot) : paths(&outputs), finished(outputs.size(), 0) {
        stop = false;
        if (!one_shot) return;
        of_process = this;
        static std::once_flag once;
        std::call_once(once, [] {
            static auto remove_all = [] { if (of_process) of_process->remove(); };
            atexit([] { remove_all(); });
            for (int s : {SIGABRT, SIGINT, SIGTERM, SIGHUP}) {
                struct sigaction sa{};
                sa.sa_handler = [](int sig) { remove_all(); ::signal(sig, SIG_DFL); ::raise(sig); };
                ::sigaction(s, &sa, nullptr);
            }
        });
    }
    ~OutputGuard() { if (!done) remove(); if (of_process == this) of_process = nullptr; }
};

// A thread that stays, because its stream on the GPU and the stack of that are slow to make.
struct StandingThread {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    StandingThread() {
        std::thread([this] {
            while (true) {
                std::function<void()> f;
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return !jobs.empty(); });
                    f = std::move(jobs.front());
                    jobs.pop_front();
                }
                f();
            }
        }).detach();
    }
    void run(std::function<void()> f) { // after those before it
        std::lock_guard<std::mutex> lk(m);
        jobs.push_back(std::move(f));
        cv.notify_one();
    }
};
// Never deleted: they may still wait when the process ends
static StandingThread& pass1_thread() { static StandingThread* t = new StandingThread; return *t; }
static StandingThread& front_thread() { static StandingThread* t = new StandingThread; return *t; }
static StandingThread& decl_thread()  { static StandingThread* t = new StandingThread; return *t; }

// The batches in work, see `overlap` in run_compile_once(): how many have been through each part
struct Pipeline {
    std::mutex m;
    std::condition_variable cv;
    uint32_t pass1_done = 0, front_done = 0, decl_done = 0, back_done = 0;
};
// The daemon starts a run when the front end is done with the run before it, which may still have batches in the back end. So the
// parts of the GPU that one run doesn't need any more go on with the next. Their batches are counted on, and each run has a thread.
struct RunLink {
    Pipeline& pipe;
    uint32_t  first_batch = 0;     // the number of this run's first batch
    bool      alone = true;        // no other run is in work
    std::function<void(const std::function<void()>&)> on_gpu;   // does something that uses the GPU, on the thread of the daemon
    std::function<bool(const std::function<void()>&)> in_front; // the same with the front end; false if that belongs to the next run
    std::function<void(uint32_t)> front_ended;                  // called with the number of batches
    std::function<void()> wait_for_last;                        // until the run before this one has ended
};

static int run_compile_once(const CliOpts& opt, DaemonState* daemon, std::vector<std::pair<std::string, int32_t>>& extra, RunLink* link = nullptr) {
    Pipeline own_pipeline;
    Pipeline& pipeline = link ? link->pipe : own_pipeline;
    auto on_gpu = [&](const std::function<void()>& f) { if (link) link->on_gpu(f); else f(); };
    int out_dir_fd = -1;
    if (!opt.out_dir.empty() && opt.emit_archive.empty()) {
        out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (out_dir_fd < 0) {
            std::error_code ec;
            std::filesystem::create_directories(opt.out_dir, ec);
            out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }
    }

    // Detect duplicate basenames across inputs (fast string scan — zero std::filesystem!)
    std::unordered_map<std::string, int> stem_counts;
    stem_counts.reserve(opt.inputs.size() * 2 + 16);
    for (const auto& p : opt.inputs) stem_counts[fast_stem(p)]++;

    // Cold-start overlap: start HIP context init in background thread IN PARALLEL with HostVfsBuilder!
    std::thread hip_init_thr;
    if (!daemon) {
        hip_init_thr = std::thread([]() {
            hipFree(0);
            HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES));
            (void)gpu_dev_info();
        });
    }

    auto wall_t0 = std::chrono::high_resolution_clock::now();
    CompileProfile tot{};
    tot.total_tus = (uint32_t)opt.inputs.size();

    // Phase 0A/0B: Host VFS Discovery + Single-Slab H2D Upload
    // In --daemon mode: 100%-sound Tier-1 VRAM Snapshot (mtime+size+ino+dir validated!) reuses
    // GpuVfs + Pass0 + Template + HeaderCache in VRAM in ~2ms (ZERO H2D, ZERO Pass0!)
    auto t0 = std::chrono::high_resolution_clock::now();
    HostVfsBuilder vfs_b;
    vfs_b.lang        = opt.lang;
    vfs_b.quote_dirs  = opt.quote_dirs;
    vfs_b.system_dirs = opt.system_dirs;
    vfs_b.after_dirs  = opt.after_dirs;
    vfs_b.extra_files = extra;
    vfs_b.prefix_maps = opt.prefix_maps;
    for (const UnitOpts& u : opt.units) vfs_b.units.push_back(u.vfs);
    const bool units = !opt.units.empty();
    const bool mixed_chars = std::any_of(opt.units.begin(), opt.units.end(), [&](const UnitOpts& u) { return ((u.compile_flags & CF_UNSIGNED_CHAR) != 0) != opt.lang.unsigned_char; });
    on_gpu([&] { gpu_frontend_set_options({opt.lang.unsigned_char, mixed_chars, opt.lang.assembler, opt.lang.short_wchar}); });
    GpuVfs vfs{};

    // The daemon keeps the headers of a command for the next one like it. Merged commands never come twice.
    std::string env_key, req_key;
    if (daemon && !units) {
        daemon->release_big_gpu_pools_if_low_vram(opt.inputs.size());
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        env_key.reserve(1024);
        env_key.append(cwd); env_key.push_back('\0');
        env_key.append(std::to_string(opt.compile_flags)); env_key.push_back('\0');
        env_key.append(std::to_string(opt.lang.version));
        for (int v : {(int)opt.lang.strict, (int)opt.lang.freestanding, (int)opt.lang.trigraphs, opt.lang.pic, opt.lang.pie, (int)opt.lang.m32, (int)opt.lang.small}) env_key.push_back((char)('0' + v));
        env_key.push_back(opt.nostdinc ? '1' : '0');
        for (const auto& m : opt.prefix_maps) { env_key.append(m.first); env_key.push_back('='); env_key.append(m.second); env_key.push_back('\0'); }
        env_key.push_back('\0');
        env_key.append(opt.builtin_inc); env_key.push_back('\0');
        for (const auto& s : opt.inc_dirs) { env_key.append("I:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.quote_dirs) { env_key.append("Q:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.system_dirs) { env_key.append("S:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.after_dirs) { env_key.append("A:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.defines) { env_key.append("D:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.force_includes) { env_key.append("F:"); env_key.append(s); env_key.push_back('\0'); }

        req_key.reserve(env_key.size() + opt.inputs.size() * 64 + 64);
        req_key.append(env_key);
        for (const auto& s : opt.inputs) { req_key.append(s); req_key.push_back('\0'); }
    }

    std::vector<int32_t> all_tu_fids;
    std::vector<uint64_t> tu_tail_weights;
    bool vfs_tier1_hit = false;
    bool have_tracking = false;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;

    bool found = false;
    int my_headers = 0;
    if (daemon) on_gpu([&] {
        if (units) daemon->release_other_headers(); else found = daemon->find_headers(req_key);
        my_headers = daemon->headers_now;
    });
    if (found) {
        const DaemonVfsSnapshot& snap = daemon->headers[my_headers].snap;
        vfs_tier1_hit   = true;
        vfs             = snap.cached_vfs;
        all_tu_fids     = snap.cached_tu_fids;
        tu_tail_weights = snap.cached_tu_weights;
        if (getenv("HIP_CC_TRACE")) {
            fprintf(stderr, "[TRACE-VFS] Daemon Tier-1 VRAM VFS+Pass0 cache HIT (%zu files, %zu dirs validated)\n",
                    snap.tracked_files.size(), snap.tracked_dirs.size());
            fflush(stderr);
        }
    } else {
        if (daemon) daemon->headers[my_headers].snap.invalidate();
        all_tu_fids = vfs_b.build_host(
            opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines,
            opt.force_includes, opt.nostdinc, opt.compile_flags,
            daemon ? &daemon->vfs_cache : nullptr);
        if (!vfs_b.macros_in_forced.empty()) {
            if (getenv("HIP_CC_TRACE")) fprintf(stderr, "[TRACE] an -include header mentions %s, which not all files define alike\n", vfs_b.macros_in_forced.begin()->c_str());
            daemon->exact_macros.insert(vfs_b.macros_in_forced.begin(), vfs_b.macros_in_forced.end());
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            return RC_NOT_ALIKE;
        }
        for (const auto& e : vfs_b.option_errors) fprintf(stderr, "hip-cc: error: %s\n", e.c_str());
        for (size_t i = 0; i < all_tu_fids.size(); i++)
            if (all_tu_fids[i] < 0) fprintf(stderr, "hip-cc: error: %s: No such file or directory\n", opt.inputs[i].c_str());
        if (!vfs_b.option_errors.empty() || std::all_of(all_tu_fids.begin(), all_tu_fids.end(), [](int32_t f) { return f < 0; })) {
            if (hip_init_thr.joinable()) hip_init_thr.join();
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            return 1;
        }
        if (all_tu_fids.size() > opt.batch_size) {
            vfs_b.compute_tu_tail_weights(all_tu_fids, tu_tail_weights);
        }

        // Join background HIP init thread right before H2D upload!
        if (hip_init_thr.joinable()) {
            hip_init_thr.join();
            // Reset wall_t0 to post-HIP-init (matches baseline wall definition; proc_wall captures true cold start!)
            wall_t0 = std::chrono::high_resolution_clock::now();
            t0 = wall_t0;
        }

        // Phase 0B: Single-Slab Bulk H2D Upload
        on_gpu([&] {
            if (daemon) {
                gpu_frontend_invalidate_pp_cache();
                if (!units) have_tracking = vfs_b.collect_tracking(tracked_files, tracked_dirs);
            }
            vfs_b.upload_to_gpu(vfs, daemon ? &daemon->headers[my_headers].slab : nullptr);
        });
        if (daemon && have_tracking) {
            DaemonVfsSnapshot& snap = daemon->headers[my_headers].snap;
            snap.req_key           = req_key;
            snap.tracked_files     = std::move(tracked_files);
            snap.tracked_dirs      = std::move(tracked_dirs);
            snap.cached_vfs        = vfs;
            snap.cached_tu_fids    = all_tu_fids;
            snap.cached_tu_weights = tu_tail_weights;
            snap.valid             = true;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    tot.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (getenv("HIP_CC_TRACE")) fprintf(stderr, "[TRACE] Files read (%.2fms)\n", tot.host_vfs_ms);

    std::vector<uint32_t> live; // the inputs that exist
    for (uint32_t i = 0; i < (uint32_t)all_tu_fids.size(); i++) if (all_tu_fids[i] >= 0) live.push_back(i);
    int failed = (int)(all_tu_fids.size() - live.size()); // the other files are compiled nevertheless
    uint32_t total_tus = (uint32_t)live.size();
    uint32_t num_waves = (total_tus + opt.batch_size - 1) / opt.batch_size;

    // Tail-Wave Scheduling (multi-wave builds):
    // Wave 0..W-2 CPU Mini-GAS+Disk runs hidden behind Wave 1..W-1 GPU; ONLY the final wave's CPU+Disk
    // adds to wall time! Place the lightest/purest TUs in the FINAL wave and interleave heavier/top_asm
    // TUs across Waves 0..W-2 (balanced VRAM & GPU load), preserving exact original `gidx` filenames!
    std::vector<uint32_t> wave_order = live;
    if (num_waves > 1 && !getenv("HIP_CC_NO_TAIL_SCHED") && tu_tail_weights.size() == all_tu_fids.size()) {
        std::vector<uint32_t> sorted_idx = live;
        std::sort(sorted_idx.begin(), sorted_idx.end(), [&](uint32_t a, uint32_t b) {
            if (tu_tail_weights[a] != tu_tail_weights[b]) return tu_tail_weights[a] > tu_tail_weights[b];
            return a < b;
        });
        uint32_t early_waves = num_waves - 1;
        uint32_t early_cnt   = early_waves * opt.batch_size;
        uint32_t last_cnt    = total_tus - early_cnt;
        // Final wave gets the lightest/purest `last_cnt` TUs
        for (uint32_t i = 0; i < last_cnt; i++) {
            wave_order[early_cnt + i] = sorted_idx[early_cnt + i];
        }
        // Interleave heavier `early_cnt` TUs round-robin across Waves 0..early_waves-1
        std::vector<uint32_t> w_fill(early_waves, 0);
        for (uint32_t r = 0; r < early_cnt; r++) {
            uint32_t w = r % early_waves;
            wave_order[w * opt.batch_size + w_fill[w]++] = sorted_idx[r];
        }
    }

    // Batch w has the files at [batch_start[w], batch_start[w + 1]) in this order. Those whose `char` is the other way go last, in batches of their own.
    std::vector<uint32_t> batch_start;
    auto unsigned_char = [&](uint32_t pos) { return units ? (opt.units[wave_order[pos]].compile_flags & CF_UNSIGNED_CHAR) != 0 : opt.lang.unsigned_char; };
    if (mixed_chars) std::stable_partition(wave_order.begin(), wave_order.end(), [&](uint32_t i) { return ((opt.units[i].compile_flags & CF_UNSIGNED_CHAR) != 0) == opt.lang.unsigned_char; });
    for (uint32_t pos = 0; pos < total_tus; pos++) if (pos == 0 || pos - batch_start.back() == opt.batch_size || unsigned_char(pos) != unsigned_char(pos - 1u)) batch_start.push_back(pos);
    num_waves = (uint32_t)batch_start.size();
    batch_start.push_back(total_tus);

    // Precompute wave-ordered output paths & basenames (using original `orig_idx` for duplicate stems!)
    std::vector<std::string> all_out_paths(total_tus);
    std::vector<std::string> all_rel_names(total_tus);
    for (uint32_t pos = 0; pos < total_tus; pos++) {
        uint32_t orig_idx = wave_order[pos];
        bool dup = stem_counts[fast_stem(opt.inputs[orig_idx])] > 1;
        if (units) {
            all_out_paths[pos] = opt.units[orig_idx].out_file;
            all_rel_names[pos] = opt.units[orig_idx].out_file;
        } else if (opt.inputs.size() == 1 && !opt.out_file.empty()) {
            all_out_paths[pos] = opt.out_file;
            all_rel_names[pos] = fast_stem(opt.out_file) + ".o";
        } else {
            make_obj_names(opt.inputs[orig_idx], opt.out_dir, orig_idx, dup,
                           all_out_paths[pos], all_rel_names[pos]);
        }
    }

    // Background --outdir 0-byte Pre-Creator:
    // On overlayfs/ext4, O_CREAT+O_TRUNC for 1,891 files takes ~120ms serially on dir inode lock,
    // while O_WRONLY into already-created 0-byte files scales to 16 threads in ~14ms!
    // Pre-create all empty `.o` files on 4 CPU threads CONCURRENTLY with the GPU compile -> 0ms critical path!
    struct OutdirPrecreator {
        std::vector<std::thread> ths;
        std::unique_ptr<std::atomic<uint32_t>[]> wave_done;
        std::vector<uint32_t> wave_counts;
        bool active = false;

        void start(int dir_fd, const std::vector<std::string>& rel_names, uint32_t batch_size, uint32_t nwaves) {
            if (dir_fd < 0 || rel_names.size() < 32 || nwaves == 0) return;
            active = true;
            wave_done.reset(new std::atomic<uint32_t>[nwaves]);
            wave_counts.resize(nwaves, 0);
            for (uint32_t w = 0; w < nwaves; w++) {
                wave_done[w].store(0, std::memory_order_relaxed);
                uint32_t ws = w * batch_size;
                uint32_t wc = (ws + batch_size <= rel_names.size()) ? batch_size : ((uint32_t)rel_names.size() - ws);
                wave_counts[w] = wc;
            }
            const unsigned nthr = 4;
            ths.reserve(nthr);
            for (unsigned t = 0; t < nthr; t++) {
                ths.emplace_back([this, dir_fd, &rel_names, batch_size, nwaves, t, nthr]() {
                    for (uint32_t w = 0; w < nwaves; w++) {
                        uint32_t ws = w * batch_size;
                        uint32_t wc = wave_counts[w];
                        uint32_t mine = 0;
                        for (uint32_t i = t; i < wc && !OutputGuard::stop; i += nthr) {
                            int fd = ::openat(dir_fd, rel_names[ws + i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                            if (fd >= 0) ::close(fd);
                            mine++;
                        }
                        if (mine > 0) wave_done[w].fetch_add(mine, std::memory_order_release);
                    }
                });
            }
        }
        bool wait_wave(uint32_t w) {
            if (!active || w >= wave_counts.size()) return false;
            uint32_t target = wave_counts[w];
            while (wave_done[w].load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
            return true;
        }
        void join_all() {
            for (auto& th : ths) if (th.joinable()) th.join();
            ths.clear();
            active = false;
        }
        ~OutdirPrecreator() { join_all(); }
    } precreator;
    static const std::vector<std::string> no_files;
    OutputGuard output_guard(opt.preprocess || opt.deps_only || !opt.emit_archive.empty() ? no_files : all_out_paths, !daemon);
    if (!opt.out_dir.empty() && opt.emit_archive.empty() && out_dir_fd >= 0 && total_tus >= 32 && !opt.preprocess && !opt.deps_only) {
        precreator.start(out_dir_fd, all_rel_names, opt.batch_size, num_waves);
    }

    // Fast D2H host buffers:
    // - In daemon mode: persistent hipHostMalloc buffers stay hot and need no allocation
    // - On cold start: allocate mmap + MADV_HUGEPAGE + parallel pre-fault on a pure-CPU background thread!
    //   ZERO HIP driver calls -> ZERO HIP mutex contention with Decl -> 13 GB/s D2H (8-9ms vs 80ms)!
    uint8_t* h_pinned[2] = {nullptr, nullptr};
    size_t   h_pinned_cap = 0;
    bool     h_pinned_is_mmap = false;
    bool     h_pinned_registered = false;
    std::thread bg_pin_thr;
    bool bg_pin_started = false;
    std::thread bg_reg_thr;
    bool bg_reg_started = false;
    auto launch_bg_pin = [&]() {
        if (daemon || bg_pin_started) return;
        bg_pin_started = true;
        bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
        size_t cap_hi = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
        size_t est = (total_tus >= 32)
                         ? std::min(cap_hi, std::max<size_t>(16ULL * 1024 * 1024, (size_t)opt.batch_size * 240ULL * 1024ULL))
                         : (8ULL * 1024 * 1024);
        h_pinned_cap = (est + 4095u) & ~size_t(4095u);
        h_pinned_is_mmap = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_pin_thr = std::thread([&h_pinned, h_pinned_cap, n_slots]() {
            for (int s = 0; s < n_slots; s++) {
                void* p = ::mmap(nullptr, h_pinned_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    ::madvise(p, h_pinned_cap, MADV_HUGEPAGE);
                    // Pre-fault pages cleanly on background CPU threads (zero HIP driver lock!)
                    uint8_t* bp = (uint8_t*)p;
                    size_t n_pages = (h_pinned_cap + 4095u) / 4096u;
                    global_vfs_pool().parallel_for(n_pages, [bp](size_t pg) {
                        bp[pg * 4096u] = 0;
                    }, 1024);
                    h_pinned[s] = bp;
                } else {
                    h_pinned[s] = nullptr;
                }
            }
        });
    };
    auto launch_bg_reg = [&]() {
        if (daemon || bg_reg_started || num_waves <= 1) return;
        launch_bg_pin();
        bg_reg_started = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_reg_thr = std::thread([&, n_slots]() { // a copy: the thread outlives this function
            if (bg_pin_thr.joinable()) bg_pin_thr.join();
            for (int s = 0; s < n_slots; s++) {
                if (h_pinned[s]) {
                    if (hipHostRegister(h_pinned[s], h_pinned_cap, hipHostRegisterDefault) == hipSuccess) {
                        h_pinned_registered = true;
                    }
                }
            }
        });
    };
    if (daemon) {
        h_pinned[0] = daemon->h_pinned[0];
        h_pinned[1] = daemon->h_pinned[1];
        h_pinned_cap = daemon->h_pinned_cap;
    } else if (total_tus >= 16) {
        // Start pure-CPU THP pre-fault immediately (overlaps with PP -> 0ms critical path!)
        launch_bg_pin();
    }
    auto join_bg_pin = [&]() {
        if (bg_reg_thr.joinable()) bg_reg_thr.join();
        if (bg_pin_thr.joinable()) bg_pin_thr.join();
    };

    std::thread writer_thr;
    bool writer_err = false;
    double async_wait_ms = 0.0;

    TuDesc* d_tus = nullptr;
    if (daemon) on_gpu([&] { d_tus = daemon->ensure_d_tus((size_t)opt.batch_size * 4u); });
    else HIP_CHECK(gpu_malloc(&d_tus, sizeof(TuDesc) * opt.batch_size * 4u));

    TokenStreamSoA local_ts[3] = {};
    TokenStreamSoA* const ts = daemon ? daemon->ts : local_ts;

    bool archive_started = false;
    std::vector<uint32_t> dropped; // positions in wave_order of the files with errors
    std::string preprocessed;
    // Frees what the end of the process frees otherwise.
    auto release_all = [&]() {
        for (TokenStreamSoA& t : local_ts) DaemonState::free_tokens(t);
        gpu_free(d_tus);
        for (uint8_t* p : h_pinned) {
            if (!p) continue;
            if (h_pinned_registered) hipHostUnregister(p);
            if (h_pinned_is_mmap) ::munmap(p, h_pinned_cap); else hipHostFree(p);
        }
        gpu_release_backend_pool();
        gpu_frontend_release_cache();
        HostVfsBuilder::free_gpu(vfs);
        gpu_memory().trim();
    };
    std::vector<VfsFileEntry> h_files; // read back when -MD asks
    std::vector<char>         h_paths;
    auto load_names = [&]() {
        if (!h_files.empty()) return;
        h_files.resize(vfs.num_files);
        h_paths.resize(vfs.paths_size);
        HIP_CHECK(hipMemcpy(h_files.data(), vfs.d_files, sizeof(VfsFileEntry) * vfs.num_files, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_paths.data(), vfs.d_paths, vfs.paths_size, hipMemcpyDeviceToHost));
    };
    auto vfs_file_name = [&](int32_t f) { load_names(); const uint64_t n = h_files[(size_t)f].path_hash; return std::string(h_paths.data() + (n >> 32) + (uint32_t)n + 1); }; // see HostVfsBuilder::prefix_maps
    auto vfs_file_dir  = [&](int32_t f) { load_names(); return h_files[(size_t)f].include_dir_id; };

    // Four batches are worked on at a time: one in each of the two halves of the front end (the #includes; macros and the lexer) and of
    // the back end (declarations; functions), each in a thread with a stream of its own. Much of all four is waiting for a few slow
    // workers, which leave most of the GPU to the others.
    struct Batch {
        std::vector<uint32_t> members; // positions in wave_order of the files that have no error so far. A file with one is left out and the others are compiled again without it.
        std::vector<uint32_t> dropped;
        CompileProfile prof{};
        std::string    messages;
        int            failed = 0;
        bool           more_headers = false;
        std::vector<TuDesc> tus;
        double         upload_ms = 0.0, front_ms = 0.0, decl_ms = 0.0;
        CompiledObjResult obj;
        std::shared_ptr<BackendRun> run;
        void drop(const std::vector<bool>& bad) {
            size_t n = 0;
            for (size_t i = 0; i < members.size(); i++) {
                if (!bad[i]) { members[n++] = members[i]; continue; }
                failed++;
                dropped.push_back(members[i]);
            }
            members.resize(n);
        }
    };
    static constexpr uint32_t BATCHES = 4u, TEXTS = 3u; // the first half of the front end has no text yet
    Batch batches[BATCHES];
    const bool overlap = (num_waves > 1 || link) && !opt.preprocess && !opt.deps_only;
    const uint32_t w_begin = link ? link->first_batch : 0u, w_end = w_begin + num_waves; // the numbers of the batches
    auto tus_of  = [&](int slot) { return d_tus + (size_t)slot * opt.batch_size; };
    auto start_front = [&](Batch& b, uint32_t w) {
        b.tus.assign(b.members.size(), TuDesc{});
        for (uint32_t i = 0; i < b.tus.size(); i++) {
            b.tus[i].tu_id = i;
            b.tus[i].vfs_file_id = all_tu_fids[wave_order[b.members[i]]];
        }
        TuDesc* const d = tus_of(w % BATCHES);
        HIP_CHECK(hipMemcpy(d, b.tus.data(), sizeof(TuDesc) * b.tus.size(), hipMemcpyHostToDevice));
        if (!opt.preprocess && !opt.deps_only) gpu_start_frontend(vfs, d, (uint32_t)b.tus.size(), (int)(w & 1u));
    };
    auto front = [&](Batch& b, uint32_t w, bool started = false) {
        TuDesc* const d_b = tus_of(w % BATCHES);
        TokenStreamSoA& text = ts[w % TEXTS];
        while (!b.members.empty()) {
        const uint32_t w_count = (uint32_t)b.members.size();
        const auto t0 = std::chrono::high_resolution_clock::now();
        if (!started) start_front(b, w);
        started = false; // the next time, some of the files are left out
        const std::vector<TuDesc>& h_tus = b.tus;
        const auto t1 = std::chrono::high_resolution_clock::now();

        b.prof = {};
        std::vector<std::string> pp_text;
        gpu_frontend_use_slot((int)(w % TEXTS), (int)(w & 1u));
        gpu_frontend_batch_chars(unsigned_char(b.members[0]));
        if (opt.preprocess || opt.deps_only) gpu_run_preprocess_only(vfs, d_b, w_count, text, opt.no_markers, opt.dump_macros, pp_text);
        else gpu_run_frontend(vfs, d_b, w_count, text, b.prof, true);
        const auto t2 = std::chrono::high_resolution_clock::now();
        b.upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        b.front_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const FrontendReport report = gpu_frontend_report(vfs);
        if (!report.missing.empty()) {
            const size_t before = extra.size();
            bool rebuild = vfs_tier1_hit; // the builder has not looked at the disk
            for (const auto& m : report.missing) {
                int32_t dir_id = -1;
                const std::string path = vfs_tier1_hit ? "" : vfs_b.find_unloaded(m.includer, m.includer_dir, m.name, m.quoted, m.next, h_tus[m.tu].vfs_file_id, dir_id);
                if (path.empty()) continue;
                if (std::none_of(extra.begin(), extra.end(), [&](const auto& e) { return e.first == path; })) extra.emplace_back(path, dir_id);
            }
            if (rebuild || extra.size() > before) { b.more_headers = true; return; }
        }
        std::vector<bool> bad(w_count, false);
        for (const auto& d : report.diags) bad[d.tu] = bad[d.tu] || d.error || units; // a unit with a message is compiled on its own, which shows it
        const bool any_bad = std::find(bad.begin(), bad.end(), true) != bad.end();
        for (const auto& d : report.diags) {
            if (any_bad && !bad[d.tu]) continue; // shown when the file is compiled again
            const std::string at = d.line ? d.file + ":" + std::to_string(d.line) : d.file;
            b.messages += at + ": " + (d.error ? "error" : "warning") + ": " + d.text + "\n";
        }
        if (any_bad && opt.preprocess && !opt.asm_text && !opt.deps_only) { // -E shows the text despite the errors, as gcc does
            for (const auto& t : pp_text) preprocessed += t;
            b.failed += (int)std::count(bad.begin(), bad.end(), true);
            return;
        }
        if (any_bad) { b.drop(bad); continue; }

        if (opt.deps || units) {
            const auto inc = gpu_frontend_included_files(w_count);
            load_names();
            std::atomic<int> not_written{0};
            global_vfs_pool().parallel_for(w_count, [&](size_t i) {
                std::vector<std::string> names;
                const UnitOpts* unit = units ? &opt.units[wave_order[b.members[i]]] : nullptr;
                if (unit && !unit->deps) return;
                if (unit) names.push_back(opt.inputs[wave_order[b.members[i]]]);
                for (int32_t f : inc[i]) {
                    const int32_t dir = vfs_file_dir(f);
                    if (f != h_tus[i].vfs_file_id && (unit ? unit->deps_user : opt.deps_user) && dir >= (int)opt.quote_dirs.size() + (int)opt.inc_dirs.size() + vfs_b.own_hi - vfs_b.own_lo) continue;
                    if (unit && (f == h_tus[i].vfs_file_id || vfs_file_name(f) == names[0])) continue;
                    if (opt.inputs[wave_order[b.members[i]]] == "-" && f == h_tus[i].vfs_file_id) continue; // standard input
                    if (vfs_file_name(f).rfind(VIRTUAL_FILE_PREFIX, 0) == 0) continue; // made by the compiler
                    names.push_back(vfs_file_name(f));
                }
                std::string obj = all_out_paths[b.members[i]], dep = unit ? unit->dep_file : opt.dep_file;
                if (opt.deps_only) obj = fast_stem(opt.inputs[wave_order[b.members[i]]]) + ".o";
                if (dep.empty()) dep = opt.deps_only ? (opt.out_file.empty() ? "-" : opt.out_file) : (has_suffix(obj, ".o") ? obj.substr(0, obj.size() - 2) : obj) + ".d";
                if (!write_text_file(dep, unit ? make_rule(unit->dep_targets, unit->deps_phony, obj, names) : make_rule(opt.dep_targets, opt.deps_phony, obj, names))) not_written++;
            }, units ? 8 : SIZE_MAX); // in order if several files can have the same output
            b.failed += not_written;
        }
        if (opt.preprocess || opt.deps_only) {
            for (uint32_t i = 0; i < pp_text.size(); i++) {
                if (opt.asm_text) (*opt.asm_text)[wave_order[b.members[i]]] = std::move(pp_text[i]);
                else preprocessed += pp_text[i];
            }
        }
        return;
        }

    };

    std::mutex&              m_batches  = pipeline.m;
    std::condition_variable& cv_batches = pipeline.cv;
    uint32_t &pass1_done = pipeline.pass1_done, &front_done = pipeline.front_done, &decl_done = pipeline.decl_done, &back_done = pipeline.back_done;
    if (!link || link->alone) pass1_done = front_done = decl_done = back_done = w_begin;
    bool     stop = false, pass1_runs = false, front_runs = false, decl_runs = false;
    auto start_back = [&](Batch& b, uint32_t w) {
        const int half = (int)(w & 1u);
        const auto t0 = std::chrono::high_resolution_clock::now();
        b.obj = CompiledObjResult{};
        b.obj.may_set_aside = units && opt.may_set_aside && b.members.size() > 1;
        if (daemon) {
            b.obj.pinned_buf = h_pinned[half];
            b.obj.pinned_cap = h_pinned_cap;
        } else {
            b.obj.start_bg_pin = [&]() { launch_bg_reg(); };
            b.obj.ensure_pinned_ready = [&, half](uint8_t*& pbuf, size_t& pcap) {
                join_bg_pin();
                pbuf = h_pinned[half];
                pcap = h_pinned[half] ? h_pinned_cap : 0;
            };
        }
        std::vector<uint32_t> flags;
        for (uint32_t m : b.members) flags.push_back(units ? opt.units[wave_order[m]].compile_flags : opt.compile_flags);
        b.run = gpu_start_backend(ts[w % TEXTS], tus_of(w % BATCHES), (uint32_t)b.members.size(), b.prof, b.obj, flags, half);
        b.decl_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };
    auto first_members = [&](uint32_t w) {
        Batch& b = batches[w % BATCHES];
        b = Batch{};
        for (uint32_t i = batch_start[w - w_begin]; i < batch_start[w - w_begin + 1u]; i++) b.members.push_back(i);
    };
    if (overlap) {
        pass1_runs = true;
        pass1_thread().run([&] {
            for (uint32_t w = w_begin; w < w_end; w++) {
                {
                    std::unique_lock<std::mutex> lk(m_batches);
                    cv_batches.wait(lk, [&] { return stop || (w < front_done + 2u && w < back_done + BATCHES); });
                    if (stop) break;
                }
                first_members(w);
                start_front(batches[w % BATCHES], w);
                std::lock_guard<std::mutex> lk(m_batches);
                pass1_done = w + 1u;
                cv_batches.notify_all();
            }
            std::lock_guard<std::mutex> lk(m_batches);
            pass1_runs = false;
            cv_batches.notify_all();
        });
        front_runs = true;
        front_thread().run([&] {
            bool all = true;
            for (uint32_t w = w_begin; w < w_end; w++) {
                {
                    std::unique_lock<std::mutex> lk(m_batches);
                    cv_batches.wait(lk, [&] { return stop || (w < pass1_done && w < back_done + TEXTS); });
                    if (stop) { all = false; break; }
                }
                front(batches[w % BATCHES], w, true);
                HIP_CHECK(hipStreamSynchronize(nullptr));
                std::lock_guard<std::mutex> lk(m_batches);
                front_done = w + 1u;
                cv_batches.notify_all();
                if (batches[w % BATCHES].more_headers) { all = false; break; }
            }
            if (link && all) link->front_ended(num_waves);
            std::lock_guard<std::mutex> lk(m_batches);
            front_runs = false;
            cv_batches.notify_all();
        });
        decl_runs = true;
        decl_thread().run([&] {
            for (uint32_t w = w_begin; w < w_end; w++) {
                {
                    std::unique_lock<std::mutex> lk(m_batches);
                    cv_batches.wait(lk, [&] { return stop || (w < front_done && w < back_done + 2u); });
                    if (stop) break;
                }
                Batch& b = batches[w % BATCHES];
                if (!b.more_headers && !b.members.empty()) start_back(b, w);
                std::lock_guard<std::mutex> lk(m_batches);
                decl_done = w + 1u;
                cv_batches.notify_all();
                if (b.more_headers) break;
            }
            std::lock_guard<std::mutex> lk(m_batches);
            decl_runs = false;
            cv_batches.notify_all();
        });
    }
    auto stop_threads = [&] {
        std::unique_lock<std::mutex> lk(m_batches);
        stop = true;
        cv_batches.notify_all();
        cv_batches.wait(lk, [&] { return !pass1_runs && !front_runs && !decl_runs; });
    };
    bool do_trace = (getenv("HIP_CC_TRACE") != nullptr);
    if (link) link->wait_for_last(); // its last batches are before these, and use the same buffers for the objects
    for (uint32_t w = w_begin; w < w_end; w++) {
        if (overlap) {
            std::unique_lock<std::mutex> lk(m_batches);
            cv_batches.wait(lk, [&] { return decl_done > w; });
        } else {
            first_members(w);
            front(batches[w % BATCHES], w);
        }
        Batch& b = batches[w % BATCHES];
        fputs(b.messages.c_str(), stderr);
        b.messages.clear();
        const auto tw_s2 = std::chrono::high_resolution_clock::now();
        while (!b.more_headers && !b.members.empty() && !opt.preprocess && !opt.deps_only) {
            if (!b.run) start_back(b, w);
            gpu_finish_backend(*b.run, daemon != nullptr);
            b.run = nullptr;
            if (b.obj.error.empty()) break;
            if (overlap) { // the front end, which knows where the place is, has gone on: it does this batch again once it is done with the next ones
                std::unique_lock<std::mutex> lk(m_batches);
                cv_batches.wait(lk, [&] { return (!front_runs || front_done >= std::min(w + TEXTS, w_end)) && (!pass1_runs || pass1_done >= std::min(w + BATCHES, w_end)); });
            }
            const uint32_t bad_tu = b.obj.error_tu;
            auto without_bad_one = [&] {
                if (overlap) front(b, w);
                if (b.more_headers) return;
                const std::string at = b.obj.error_off != UINT32_MAX ? gpu_frontend_location(vfs, bad_tu, b.obj.error_off) : "";
                fprintf(stderr, "%s: error: %s: %s\n", at.empty() ? "hip-cc" : at.c_str(), all_rel_names[b.members[bad_tu]].c_str(), b.obj.error.c_str());
                std::vector<bool> bad_obj(b.members.size(), false);
                bad_obj[bad_tu] = true;
                b.drop(bad_obj);
                front(b, w);
            };
            if (!link) without_bad_one();
            else if (!link->in_front(without_bad_one)) { // another run has the front end by now
                if (getenv("HIP_CC_TRACE") || getenv("HIP_CC_DAEMON_LOG")) fprintf(stderr, "[DAEMON] %s: %s\n", all_rel_names[b.members[bad_tu]].c_str(), b.obj.error.c_str());
                for (uint32_t i = 0; i < b.members.size(); i++) if (i != bad_tu) opt.unit_again(wave_order[b.members[i]]);
                b.members.clear();
                b.obj = CompiledObjResult{};
            }
        }
        Batch batch = std::move(b);
        CompiledObjResult obj_out = std::move(batch.obj);
        const std::vector<uint32_t>& members = batch.members;
        const uint32_t w_count = (uint32_t)members.size();
        CompileProfile& wp = batch.prof;
        if (opt.set_aside) *opt.set_aside += obj_out.set_aside.size();
        if (opt.unit_aside) for (uint32_t i : obj_out.set_aside) opt.unit_aside(wave_order[members[i]]);
        failed += batch.failed;
        dropped.insert(dropped.end(), batch.dropped.begin(), batch.dropped.end());
        if (batch.more_headers) {
            if (overlap) stop_threads();
            if (writer_thr.joinable()) writer_thr.join();
            precreator.join_all();
            join_bg_pin();
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            if (daemon) daemon->headers[my_headers].snap.invalidate();
            else release_all();
            output_guard.done = true;
            return RC_MORE_HEADERS;
        }
        if (overlap) {
            std::lock_guard<std::mutex> lk(m_batches);
            back_done = w + 1u; // from here on, only `batch` and the objects are needed
            cv_batches.notify_all();
        }
        if (members.empty() || opt.preprocess || opt.deps_only) continue;
        auto tw_s3 = std::chrono::high_resolution_clock::now();

        double this_join_ms = 0.0;
        if (writer_thr.joinable()) {
            auto twj0 = std::chrono::high_resolution_clock::now();
            writer_thr.join();
            auto twj1 = std::chrono::high_resolution_clock::now();
            this_join_ms = std::chrono::duration<double, std::milli>(twj1 - twj0).count();
            async_wait_ms += this_join_ms;
        }
        if (do_trace) {
            double h2d_ms = batch.upload_ms;
            double fe_w   = batch.front_ms;
            double fe_g   = wp.gpu_preprocess_ms + wp.gpu_lex_dfa_ms + wp.gpu_lex_tok_ms + wp.gpu_struct_idx_ms;
            double be_w   = std::chrono::duration<double, std::milli>(tw_s3 - tw_s2).count();
            double be_g   = wp.gpu_decl_pass_ms + wp.gpu_func_sort_ms + wp.gpu_func_parse_ir_ms +
                            wp.gpu_ir_opt_regalloc_ms + wp.gpu_x86_lower_ms + wp.gpu_elf_build_ms + wp.d2h_ms;
            fprintf(stderr, "[TRACE-WAVE %u] tus=%u h2d=%.2fms | FE_wall=%.2f FE_gpu=%.2f (gap=%.2fms) | DECL_wall=%.2f BE_wall=%.2f BE_gpu+d2h=%.2f | join=%.2fms\n",
                    w, w_count, h2d_ms, fe_w, fe_g, fe_w - fe_g, batch.decl_ms, be_w, be_g, this_join_ms);
            fflush(stderr);
        }

        auto tw0 = std::chrono::high_resolution_clock::now();
        bool wave_precreated = precreator.wait_wave(w);
        OutputSink sink;
        sink.dir_fd = (opt.inputs.size() == 1 && !opt.out_file.empty()) || units ? -1 : out_dir_fd;
        auto report_units = [&opt, &output_guard, ids = [&] { std::vector<std::pair<uint32_t, uint32_t>> v; if (units) for (uint32_t m : members) v.push_back({m, wave_order[m]}); return v; }(), aside = obj_out.set_aside](bool written) {
            for (uint32_t i = 0; i < ids.size(); i++) {
                const auto [output, id] = ids[i];
                const bool ok = written && std::find(aside.begin(), aside.end(), i) == aside.end();
                if (ok) output_guard.finished[output] = 1;
                opt.unit_done(id, ok);
            }
        };
        sink.archive_path = opt.emit_archive;
        sink.paths.resize(w_count);
        sink.rel_names.resize(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            sink.paths[i] = all_out_paths[members[i]];
            sink.rel_names[i] = all_rel_names[members[i]];
        }
        bool append_ar = archive_started;
        archive_started = true;

        if (obj_out.async_finalize_and_write) {
            auto fn = std::move(obj_out.async_finalize_and_write);
            if (num_waves > 1) {
                writer_thr = std::thread([fn = std::move(fn), sink = std::move(sink), append_ar, &writer_err, report_units]() {
                    const bool ok = fn(sink, append_ar);
                    if (!ok) writer_err = true;
                    report_units(ok);
                });
            } else {
                const bool ok = fn(sink, append_ar);
                report_units(ok);
                if (!ok) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        } else {
            WriteJob job;
            bool used_pinned = (obj_out.pinned_buf && obj_out.total_bytes > 0 && obj_out.total_bytes <= obj_out.pinned_cap && obj_out.elf_buf.empty());
            if (used_pinned) {
                job.base_ptr = obj_out.pinned_buf;
            } else {
                job.fallback_buf = std::move(obj_out.elf_buf);
                job.base_ptr = job.fallback_buf.data();
            }
            job.tu_off  = std::move(obj_out.tu_off);
            job.tu_size = std::move(obj_out.tu_size);
            job.sink    = std::move(sink);
            job.append_archive = append_ar;
            job.precreated = wave_precreated;

            if (num_waves > 1) {
                writer_thr = std::thread([j = std::move(job), &writer_err, report_units]() {
                    bool e = false;
                    write_all_parallel(j, e);
                    if (e) writer_err = true;
                    report_units(!e);
                });
            } else {
                bool e1 = false;
                write_all_parallel(job, e1);
                report_units(!e1);
                if (e1) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        }
        auto tw1 = std::chrono::high_resolution_clock::now();
        wp.host_write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        tot.gpu_preprocess_ms      += wp.gpu_preprocess_ms;
        tot.gpu_lex_dfa_ms         += wp.gpu_lex_dfa_ms;
        tot.gpu_lex_tok_ms         += wp.gpu_lex_tok_ms;
        tot.gpu_struct_idx_ms      += wp.gpu_struct_idx_ms;
        tot.gpu_decl_pass_ms       += wp.gpu_decl_pass_ms;
        tot.gpu_func_sort_ms       += wp.gpu_func_sort_ms;
        tot.gpu_func_parse_ir_ms   += wp.gpu_func_parse_ir_ms;
        tot.gpu_ir_opt_regalloc_ms += wp.gpu_ir_opt_regalloc_ms;
        tot.gpu_x86_lower_ms       += wp.gpu_x86_lower_ms;
        tot.gpu_elf_build_ms       += wp.gpu_elf_build_ms;
        tot.d2h_ms                 += wp.d2h_ms;
        tot.host_write_ms          += wp.host_write_ms;
        tot.total_funcs            += wp.total_funcs;
        tot.total_tokens           += wp.total_tokens;
        tot.total_pp_bytes         += wp.total_pp_bytes;
        tot.total_code_bytes       += wp.total_code_bytes;
    }
    if (overlap) stop_threads(); // they use what ends with this function

    if (writer_thr.joinable()) {
        auto tw0 = std::chrono::high_resolution_clock::now();
        writer_thr.join();
        auto tw1 = std::chrono::high_resolution_clock::now();
        async_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    precreator.join_all();
    for (uint32_t pos : dropped) {
        struct stat st{};
        if (!opt.preprocess && !opt.deps_only && opt.emit_archive.empty() && ::stat(all_out_paths[pos].c_str(), &st) == 0 && S_ISREG(st.st_mode)) ::unlink(all_out_paths[pos].c_str());
    }
    if (opt.preprocess && !opt.asm_text && !opt.deps_only && !(failed && preprocessed.empty()))
        if (!write_text_file(opt.out_file.empty() ? "-" : opt.out_file, preprocessed)) failed++;
    if (out_dir_fd >= 0) ::close(out_dir_fd);
    tot.host_write_ms += async_wait_ms;
    if (writer_err) {
        join_bg_pin();
        return 1;
    }

    output_guard.done = true;

    auto wall_t1 = std::chrono::high_resolution_clock::now();
    tot.total_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

    if (opt.profile) {
        double gpu_total = tot.gpu_preprocess_ms + tot.gpu_lex_dfa_ms + tot.gpu_lex_tok_ms +
                           tot.gpu_struct_idx_ms + tot.gpu_decl_pass_ms + tot.gpu_func_sort_ms +
                           tot.gpu_func_parse_ir_ms + tot.gpu_ir_opt_regalloc_ms +
                           tot.gpu_x86_lower_ms + tot.gpu_elf_build_ms;
        printf("[hip-cc profile] TUs=%u Waves=%u Funcs=%u Tokens=%u PP=%.2fMB Code=%.1fKB%s\n",
               tot.total_tus, num_waves, tot.total_funcs, tot.total_tokens,
               tot.total_pp_bytes / 1048576.0, tot.total_code_bytes / 1024.0,
               daemon ? " [Daemon]" : "");
        printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
               tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
               tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
               tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
               tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
        printf("  GPU_Total=%.2fms | Wall_Total=%.2fms\n", gpu_total, tot.total_wall_ms);
    }

    fflush(stdout);
    fflush(stderr);

    if (daemon) {
        return failed ? 1 : 0;
    }

    // Fast teardown on cold start (skips ~100-170ms of HIP context/pool teardown & C++ static destructors!)
    if (!getenv("HIP_CC_CLEAN_EXIT")) {
        _exit(failed ? 1 : 0);
    }

    join_bg_pin();
    release_all();
    return failed ? 1 : 0;
}

static int run_compile(const CliOpts& opt, DaemonState* daemon) {
    std::vector<std::pair<std::string, int32_t>> extra;
    int rc;
    do rc = run_compile_once(opt, daemon, extra); while (rc == RC_MORE_HEADERS);
    return rc;
}

// ============================================================
// Resident GPU Compiler Daemon & Ultra-Fast Unix-Socket Client
// Turns 400-570ms HIP startup into <0.5ms IPC!
// ============================================================
static constexpr uint32_t DAEMON_MAGIC = 0x47505543u; // "GPUC"
static constexpr uint32_t DCMD_COMPILE = 1u;
static constexpr uint32_t DCMD_STOP    = 2u;
static const char* const DAEMON_ENV_KEYS[] = {
    "HIP_CC_TRACE", "HIP_CC_OPT_LIMIT", "HIP_CC_KEEP_ASM", "HIP_CC_NO_INPROC_ASM", "HIP_CC_NO_TAIL_SCHED", "HIP_CC_DISK_THREADS"
};


static std::string default_daemon_sock() {
    if (const char* e = getenv("HIP_CC_DAEMON_SOCK")) {
        if (e[0]) return std::string(e);
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "/tmp/hip_cc_daemon_%u.sock", (unsigned)getuid());
    return std::string(buf);
}

static bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    b.insert(b.end(), t, t + 4);
}
static void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u32(b, (uint32_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static bool read_u32_fd(int fd, uint32_t& out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return false;
    out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return true;
}
static bool read_str_fd(int fd, std::string& out) {
    uint32_t len = 0;
    if (!read_u32_fd(fd, len) || len > (64u << 20)) return false;
    out.resize(len);
    if (len > 0 && !read_all_fd(fd, &out[0], len)) return false;
    return true;
}

static int connect_daemon_sock(const std::string& sock_path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) { ::close(fd); return -1; }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static int run_daemon_client(int argc, char** argv, const std::string& sock_path, bool stop_cmd) {
    int fd = connect_daemon_sock(sock_path);
    if (fd < 0 && !stop_cmd) {
        // Auto-spawn detached resident daemon in background!
        char exe_path[4096];
        ssize_t el = ::readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
        if (el > 0) {
            exe_path[el] = '\0';
            pid_t pid = ::fork();
            if (pid == 0) {
                ::setsid();
                int devnull = ::open("/dev/null", O_RDWR);
                if (devnull >= 0) {
                    ::dup2(devnull, STDIN_FILENO);
                    ::dup2(devnull, STDOUT_FILENO);
                    ::dup2(devnull, STDERR_FILENO);
                    if (devnull > 2) ::close(devnull);
                }
                ::unsetenv("HIP_CC_DAEMON");
                char* dargv[] = { exe_path, (char*)"--daemon", (char*)"--daemon-sock", (char*)sock_path.c_str(), nullptr };
                ::execv(exe_path, dargv);
                _exit(127);
            }
            // Wait up to 10s for daemon socket to come up
            for (int tries = 0; tries < 2000; tries++) {
                usleep(5000);
                fd = connect_daemon_sock(sock_path);
                if (fd >= 0) break;
            }
        }
    }
    if (fd < 0) {
        if (stop_cmd) return 0; // already stopped
        fprintf(stderr, "hip-cc --client: cannot connect to daemon at %s\n", sock_path.c_str());
        return 1;
    }

    std::vector<uint8_t> req;
    req.reserve(1024);
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, stop_cmd ? DCMD_STOP : DCMD_COMPILE);

    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        write_str(req, cwd);

        std::vector<std::pair<std::string, std::string>> envs;
        for (const char* k : DAEMON_ENV_KEYS) {
            if (const char* v = getenv(k)) envs.emplace_back(k, v);
        }
        write_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { write_str(req, kv.first); write_str(req, kv.second); }

        write_u32(req, (uint32_t)argc);
        for (int i = 0; i < argc; i++) write_str(req, argv[i]);
    }

    if (!write_all_fd(fd, req.data(), req.size())) {
        ::close(fd);
        return 1;
    }

    uint32_t rc_u = 1;
    std::string out_s, err_s;
    if (!read_u32_fd(fd, rc_u) || !read_str_fd(fd, out_s) || !read_str_fd(fd, err_s)) {
        ::close(fd);
        return 1;
    }
    ::close(fd);
    if (!out_s.empty()) write_all_fd(STDOUT_FILENO, out_s.data(), out_s.size());
    if (!err_s.empty()) write_all_fd(STDERR_FILENO, err_s.data(), err_s.size());
    _exit((int)(int32_t)rc_u);
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon);

struct DaemonRequest {
    int fd = -1;
    uint32_t cmd = 0;
    std::string cwd;
    std::vector<std::pair<std::string, std::string>> envs;
    std::vector<std::string> args;
    std::unique_ptr<CliOpts> opt; // of a request that can be merged

    bool read() {
        uint32_t magic = 0, nenv = 0, nargs = 0;
        if (!read_u32_fd(fd, magic) || magic != DAEMON_MAGIC || !read_u32_fd(fd, cmd)) return false;
        if (cmd == DCMD_STOP) return true;
        if (cmd != DCMD_COMPILE || !read_str_fd(fd, cwd) || !read_u32_fd(fd, nenv) || nenv > 64u) return false;
        envs.resize(nenv);
        for (auto& e : envs) if (!read_str_fd(fd, e.first) || !read_str_fd(fd, e.second)) return false;
        if (!read_u32_fd(fd, nargs) || nargs > (1u << 20)) return false;
        args.resize(nargs);
        for (auto& a : args) if (!read_str_fd(fd, a)) return false;
        return true;
    }
    void answer(int rc, const std::string& out_s, const std::string& err_s) {
        std::vector<uint8_t> resp;
        resp.reserve(16 + out_s.size() + err_s.size());
        write_u32(resp, (uint32_t)(int32_t)rc);
        write_str(resp, out_s);
        write_str(resp, err_s);
        write_all_fd(fd, resp.data(), resp.size());
        ::close(fd);
        fd = -1;
    }
    // `-c` of one C or .S file. The rest is up to merge_key().
    bool may_merge() const {
        bool c = false;
        int files = 0;
        for (size_t i = 1; i < args.size(); i++) {
            c = c || args[i] == "-c";
            files += (has_suffix(args[i], ".c") || has_suffix(args[i], ".S")) && args[i][0] != '-';
        }
        return c && files == 1;
    }
    bool is_assembly() const {
        return std::any_of(args.begin() + 1, args.end(), [](const std::string& a) { return has_suffix(a, ".S") && a[0] != '-'; });
    }
};

static bool is_kernel(const CliOpts& o) { return (o.compile_flags & CF_KERNEL_MODEL) || defines_kernel(o); }
// The macros that the options define, without those of -D. There are few different sets.
static const Predefines& predefined(const CliOpts& o) {
    static std::map<std::vector<long>, Predefines> known;
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    const LangOpts& l = o.lang;
    const auto [it, is_new] = known.try_emplace({l.version, l.strict, l.freestanding, l.trigraphs, l.unsigned_char, l.short_wchar, l.m32, l.assembler, l.optimize, l.small, l.pic, l.pie, is_kernel(o)});
    if (is_new) {
        it->second.init(l, is_kernel(o));
        for (const char* m : {"__DATE__", "__TIME__"}) it->second.undef(m);
    }
    return it->second;
}

// What the files of a batch can differ in, besides -I directories and macros: predefined macros, and more -include files than the others
static std::string unit_kind(const CliOpts& o) {
    std::string k = std::to_string(o.compile_flags);
    for (int v : {(int)o.lang.freestanding, o.lang.pic, o.lang.pie, (int)o.lang.optimize, (int)o.lang.small, (int)is_kernel(o)}) k += ' ' + std::to_string(v);
    for (const auto& f : o.force_includes) k += '\0' + f;
    return k;
}

// Commands with the same key can be merged, whatever their other -I directories and their macros.
// `exact`: macros that have to be the same, see DaemonState::exact_macros.
static std::string merge_key(const DaemonRequest& r, const std::set<std::string>& exact) {
    const CliOpts& o = *r.opt;
    if (!o.compile_only || o.asm_out || o.preprocess || o.deps_only || o.profile || o.inputs.size() + o.asm_inputs.size() != 1 || !o.link_args.empty() ||
        !o.out_dir.empty() || !o.emit_archive.empty() || !o.units.empty() || o.out_file.empty() || (!o.inputs.empty() && o.inputs[0] == "-")) return "";
    std::string k = r.cwd;
    auto add = [&](const std::string& s) { k += '\0'; k += s; };
    for (const auto& e : r.envs) { add(e.first); add(e.second); }
    add(o.asm_inputs.empty() ? "C" : "S"); add(std::to_string(o.compile_flags & CF_SHARED)); add(std::to_string(o.lang.version)); add(o.builtin_inc);
    for (int v : {(int)o.lang.strict, (int)o.lang.trigraphs, (int)o.lang.m32, (int)o.nostdinc}) add(std::to_string(v));
    for (const auto& m : o.prefix_maps) { add(m.first); add(m.second); }
    for (const auto* l : {&o.quote_dirs, &o.system_dirs, &o.after_dirs}) { add("|"); for (const auto& s : *l) add(s); }
    add(o.inc_dirs.empty() ? "" : o.inc_dirs[0]);
    std::set<std::string> names;
    for (const auto& d : std::set<std::string>(o.defines.begin(), o.defines.end())) { // the same option twice is fine
        const bool undef = d.rfind("-U", 0) == 0;
        const std::string n = macro_name(undef ? d.substr(2) : d);
        const bool params = !undef && d.compare(n.size(), 1, "(") == 0;
        if (undef || params || exact.count(n)) add(d);
        if (!names.insert(n).second) return ""; // the order counts
    }
    if (!exact.empty()) for (const auto& m : predefined(o).list) if (exact.count(m.name)) add(m.text);
    if (!o.asm_inputs.empty()) { // it is only preprocessed, all of it with the same macros
        add(std::to_string(o.compile_flags));
        add(unit_kind(o));
    }
    return k;
}

// Sorts the files of a group so that one of the most common kind is first. Returns those that can't be in a batch with it.
static std::vector<DaemonRequest*> split_units(std::vector<DaemonRequest*>& reqs) {
    std::map<std::string, size_t> kinds;
    for (const DaemonRequest* r : reqs) kinds[unit_kind(*r->opt)]++;
    const auto most = std::max_element(kinds.begin(), kinds.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    std::stable_partition(reqs.begin(), reqs.end(), [&](const DaemonRequest* r) { return unit_kind(*r->opt) == most->first; });
    const std::vector<std::string>& forced = reqs[0]->opt->force_includes;
    const auto rest = std::stable_partition(reqs.begin(), reqs.end(), [&](const DaemonRequest* r) {
        const auto& f = r->opt->force_includes;
        return f.size() >= forced.size() && std::equal(forced.begin(), forced.end(), f.begin());
    });
    std::vector<DaemonRequest*> others(rest, reqs.end());
    reqs.erase(rest, reqs.end());
    return others;
}

static bool assemble(const std::string& text, const std::string& path, const CliOpts& opt, const std::string& obj, std::vector<std::string>& messages);

// Compiles files with different -I directories, macro values and outputs as one batch, and answers the requests
// whose file compiled without a message. .S files are only preprocessed by the GPU; the processor assembles them.
// link: for a run that others can follow, see RunLink. Then `later` gets the files for another run: with `true` those that need larger tables
// than the others, which is for a run of its own with `large`, and with `false` those that nothing is wrong with.
struct UnitJob { std::vector<DaemonRequest*> reqs; bool large = false; const void* from = nullptr; }; // from: the run that they have been in
static int run_units(const UnitJob& job, DaemonState& daemon, RunLink* link, const std::function<void(DaemonRequest*, bool)>& later) {
    const std::vector<DaemonRequest*>& reqs = job.reqs;
    CliOpts all = *reqs[0]->opt; // split_units() put the kind that most are of first
    const bool assembly = !all.asm_inputs.empty();
    all.inputs.clear();
    all.asm_inputs.clear();
    all.out_file.clear();
    all.dep_file.clear();
    all.dep_targets.clear();
    all.deps = false;
    all.batch_size = (uint32_t)daemon.units();
    // The directories at the start that all have, and the macros that all define alike, are shared.
    size_t common = all.inc_dirs.size();
    std::map<std::string, size_t> uses; // of a -D option
    for (const DaemonRequest* r : reqs) {
        const CliOpts& o = *r->opt;
        size_t k = 0;
        while (k < common && k < o.inc_dirs.size() && o.inc_dirs[k] == all.inc_dirs[k]) k++;
        common = k;
        for (const auto& d : std::set<std::string>(o.defines.begin(), o.defines.end())) uses[d]++;
    }
    auto shared = [&](const std::string& d) { return uses[d] == reqs.size(); };
    all.inc_dirs.resize(common);
    all.defines.erase(std::remove_if(all.defines.begin(), all.defines.end(), [&](const std::string& d) { return !shared(d); }), all.defines.end());
    if (assembly) {
        all.preprocess = all.lang.assembler = true;
        all.no_markers = all.dump_macros = false;
        all.defines.insert(all.defines.begin(), "__ASSEMBLER__");
    }
    std::vector<DaemonRequest*> left = reqs;
    std::vector<std::pair<std::string, int32_t>> extra;
    int rc = RC_MORE_HEADERS;
    bool again = false; // the files that were set aside because they need larger tables are left: together they are faster than one after the other
    while ((rc == RC_MORE_HEADERS || again) && left.size() > (assembly || link ? 0u : 1u)) {
        std::vector<std::string> text(left.size());
        CliOpts o = all;
        for (const DaemonRequest* r : left) {
            const CliOpts& c = *r->opt;
            UnitOpts u;
            u.out_file = c.out_file; u.dep_file = c.dep_file; u.dep_targets = c.dep_targets;
            u.deps = c.deps; u.deps_user = c.deps_user; u.deps_phony = c.deps_phony;
            u.vfs.inc_dirs.assign(c.inc_dirs.begin() + (long)common, c.inc_dirs.end());
            for (const auto& d : std::set<std::string>(c.defines.begin(), c.defines.end())) if (!shared(d)) u.vfs.defines.push_back(d);
            u.compile_flags = c.compile_flags;
            u.vfs.force_includes.assign(c.force_includes.begin() + (long)all.force_includes.size(), c.force_includes.end());
            if (const Predefines &ours = predefined(all), &its = predefined(c); &ours != &its || u.compile_flags != all.compile_flags || !u.vfs.force_includes.empty()) {
                std::vector<std::string> macros = Predefines::options_between(ours, its);
                macros.erase(std::remove_if(macros.begin(), macros.end(), [&](const std::string& m) { // what the command says about them counts
                    return std::any_of(c.defines.begin(), c.defines.end(), [&](const std::string& d) { return Predefines::option_name(d) == Predefines::option_name(m); });
                }), macros.end());
                u.vfs.defines.insert(u.vfs.defines.begin(), macros.begin(), macros.end());
            }
            o.inputs.push_back(assembly ? c.asm_inputs[0].first : c.inputs[0]);
            o.units.push_back(std::move(u));
        }
        o.may_set_aside = !again && !job.large;
        if (link) {
            o.unit_aside = [&](uint32_t i) { later(left[i], true); };
            o.unit_again = [&](uint32_t i) { later(left[i], false); };
        }
        size_t set_aside = 0;
        o.set_aside = &set_aside;
        if (assembly) o.asm_text = &text;
        o.unit_done = [&](uint32_t i, bool ok) { if (ok) left[i]->answer(0, "", ""); };
        if (getenv("HIP_CC_TRACE")) {
            fprintf(stderr, "[TRACE-UNITS]");
            for (const UnitOpts& u : o.units) fprintf(stderr, " %s", u.out_file.c_str());
            fprintf(stderr, "\n");
        }
        rc = run_compile_once(o, &daemon, extra, link);
        if (link) link->alone = true; // if this has to be done again, the run before has ended
        if (assembly && rc != RC_MORE_HEADERS) global_vfs_pool().parallel_for(left.size(), [&](size_t i) {
            std::vector<std::string> messages;
            const CliOpts& c = *left[i]->opt;
            if (!text[i].empty() && assemble(text[i], c.asm_inputs[0].first, c, c.out_file, messages) && messages.empty()) left[i]->answer(0, "", "");
        }, 1);
        left.erase(std::remove_if(left.begin(), left.end(), [](const DaemonRequest* r) { return r->fd < 0; }), left.end());
        again = !link && rc != RC_MORE_HEADERS && rc != RC_NOT_ALIKE && !again && set_aside > 1u;
    }
    return rc;
}

static int run_daemon_server(const std::string& sock_path) {
    signal(SIGPIPE, SIG_IGN);

    // There is one daemon for a socket. Before anything that takes memory, because many can be started at once. A client
    // that starts one has the lock and hands it over; without that, one that is about to end gets some time.
    int lock = -1;
    if (const char* e = getenv("HIP_CC_DAEMON_LOCK_FD")) lock = atoi(e);
    ::unsetenv("HIP_CC_DAEMON_LOCK_FD");
    if (lock >= 0) ::fcntl(lock, F_SETFD, FD_CLOEXEC);
    else {
        lock = ::open((sock_path + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (lock < 0) { perror("hip-cc --daemon lock"); return 1; }
        for (int tries = 0; ::flock(lock, LOCK_EX | LOCK_NB) != 0; tries++) {
            if (tries == 100) { fprintf(stderr, "hip-cc --daemon: another one uses %s\n", sock_path.c_str()); return 1; }
            usleep(100000);
        }
    }

    DaemonState daemon;
    daemon.init_once();

    ::unlink(sock_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { perror("hip-cc --daemon socket"); return 1; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        fprintf(stderr, "hip-cc --daemon: socket path too long\n");
        ::close(srv);
        return 1;
    }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("hip-cc --daemon bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 64) != 0) {
        perror("hip-cc --daemon listen");
        ::close(srv);
        return 1;
    }

    int orig_out = ::dup(STDOUT_FILENO);
    int orig_err = ::dup(STDERR_FILENO);
    int mf_out = (int)::syscall(SYS_memfd_create, "hip_cc_out", 0);
    int mf_err = (int)::syscall(SYS_memfd_create, "hip_cc_err", 0);
    if (::listen(srv, 4096) != 0) perror("hip-cc --daemon listen");

    // A thread takes the requests, so that the ones that come while the GPU is busy can be merged.
    std::mutex mtx;
    std::condition_variable arrived;
    std::deque<std::unique_ptr<DaemonRequest>> queue;
    std::chrono::steady_clock::time_point last_arrival;
    bool stopping = false;
    std::thread([&] {
        while (true) {
            int cfd = ::accept4(srv, nullptr, nullptr, SOCK_CLOEXEC);
            if (cfd < 0) { if (errno == EINTR || errno == ECONNABORTED || errno == EMFILE) { usleep(1000); continue; } break; }
            auto r = std::make_unique<DaemonRequest>();
            r->fd = cfd;
            const bool ok = r->read();
            std::lock_guard<std::mutex> g(mtx);
            if (ok && r->cmd == DCMD_STOP) stopping = true;
            if (ok) { queue.push_back(std::move(r)); last_arrival = std::chrono::steady_clock::now(); } else ::close(cfd);
            arrived.notify_all();
        }
    }).detach();

    // Runs `work` in the directory and with the variables of a request. Returns what it printed.
    auto run_for = [&](const DaemonRequest& r, const std::function<int()>& work, std::string& out_s, std::string& err_s) {
        for (const char* k : DAEMON_ENV_KEYS) ::unsetenv(k);
        for (const auto& kv : r.envs) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (!r.cwd.empty()) { int cr = ::chdir(r.cwd.c_str()); (void)cr; }
        for (int fd : {mf_out, mf_err}) { if (::ftruncate(fd, 0) != 0) {} ::lseek(fd, 0, SEEK_SET); }
        fflush(stdout); fflush(stderr);
        ::dup2(mf_out, STDOUT_FILENO);
        if (!getenv("HIP_CC_DAEMON_DEBUG")) ::dup2(mf_err, STDERR_FILENO);
        const int rc = work();
        fflush(stdout); fflush(stderr);
        ::dup2(orig_out, STDOUT_FILENO);
        ::dup2(orig_err, STDERR_FILENO);
        auto read_memfd = [](int mfd) {
            const off_t sz = ::lseek(mfd, 0, SEEK_END);
            std::string s;
            if (sz > 0) { s.resize((size_t)sz); ::lseek(mfd, 0, SEEK_SET); read_all_fd(mfd, &s[0], (size_t)sz); }
            return s;
        };
        out_s = read_memfd(mf_out);
        err_s = read_memfd(mf_err);
        return rc;
    };

    auto lap = [t = std::chrono::steady_clock::now()]() mutable { // milliseconds since the last call
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
        return ms;
    };
    // How many of n waiting commands to take. While more keep coming, those that don't fill a batch wait for them, because a batch that isn't
    // full takes almost as long as one that is.
    auto whole_batches = [&](size_t n) {
        const size_t full = daemon.units();
        return n >= full && std::chrono::steady_clock::now() - last_arrival < std::chrono::milliseconds(5) ? n / full * full : n;
    };
    // Sorts requests into groups that can be compiled together.
    auto group = [&](const std::vector<DaemonRequest*>& reqs, std::deque<UnitJob>& jobs) {
        std::map<std::string, std::vector<DaemonRequest*>> groups;
        for (DaemonRequest* r : reqs) if (const std::string key = merge_key(*r, daemon.exact_macros); !key.empty()) groups[key].push_back(r);
        while (!groups.empty()) {
            std::vector<DaemonRequest*> alike = std::move(groups.begin()->second);
            const std::string key = groups.begin()->first;
            groups.erase(groups.begin());
            if (std::vector<DaemonRequest*> others = split_units(alike); !others.empty()) groups[key + "+"] = std::move(others);
            jobs.push_back({std::move(alike)});
        }
        std::stable_sort(jobs.begin(), jobs.end(), [](const UnitJob& a, const UnitJob& b) { return a.reqs.size() > b.reqs.size(); });
    };
    // Reads the options of requests and sorts these into groups. Those with a mistake or a warning about them are left: they are compiled alone, which shows it.
    auto read_and_group = [&](std::vector<DaemonRequest*> reqs, std::deque<UnitJob>& jobs) {
        global_vfs_pool().parallel_for(reqs.size(), [&](size_t i) {
            std::vector<char*> argv;
            for (auto& a : reqs[i]->args) argv.push_back(&a[0]);
            CliOpts opt;
            if (parse_cli_opts((int)argv.size(), argv.data(), opt, false) && opt.warnings.empty()) reqs[i]->opt = std::make_unique<CliOpts>(std::move(opt));
        }, 16);
        reqs.erase(std::remove_if(reqs.begin(), reqs.end(), [](const DaemonRequest* r) { return !r->opt; }), reqs.end());
        group(reqs, jobs);
    };
    auto same_place = [](const DaemonRequest& a, const DaemonRequest& b) { return a.cwd == b.cwd && a.envs == b.envs; };
    // Compiles `jobs`, and whatever else comes in the meantime and can be compiled in the same place, as runs that follow each other without
    // a gap, see RunLink. All but the assembly files and those of other places. Called in this place. `work` owns the requests.
    auto run_chain = [&](std::deque<UnitJob>& jobs, std::vector<std::unique_ptr<DaemonRequest>>& work) {
        struct Run {
            UnitJob job;
            RunLink link;
            std::thread thread;
            bool front_ended = false, ended = false, has_next = false, seen = false;
            uint32_t batches = 0;
            int rc = 0;
        };
        struct Task { const std::function<void()>* f; bool done = false; };
        auto since = [t = std::chrono::steady_clock::now()] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
        const DaemonRequest& first = *jobs[0].reqs[0];
        Pipeline pipe;
        std::list<Run> runs;
        std::deque<Task*> tasks; // for this thread, from those of the runs
        auto here = [&](const UnitJob& j) { return !j.reqs[0]->is_assembly() && same_place(*j.reqs[0], first); };
        auto start = [&](UnitJob job) { // with the lock
            if (getenv("HIP_CC_DAEMON_LOG")) fprintf(stderr, "[DAEMON] %.0f ms: run %zu with %zu files%s\n", since(), runs.size(), job.reqs.size(), job.large ? ", large tables" : "");
            Run* const last = runs.empty() ? nullptr : &runs.back();
            runs.push_back({std::move(job), {pipe}});
            Run& r = runs.back();
            if (last) { last->has_next = true; r.link.first_batch = last->link.first_batch + last->batches; }
            r.link.alone  = std::all_of(runs.begin(), std::prev(runs.end()), [](const Run& o) { return o.ended; }); // the last one may have ended early, and not those before
            r.link.on_gpu = [&](const std::function<void()>& f) {
                Task t{&f};
                std::unique_lock<std::mutex> lk(mtx);
                tasks.push_back(&t);
                arrived.notify_all();
                arrived.wait(lk, [&] { return t.done; });
            };
            r.link.in_front = [&](const std::function<void()>& f) {
                bool ours = false;
                r.link.on_gpu([&] { ours = !r.has_next; if (ours) f(); });
                return ours;
            };
            r.link.front_ended = [&](uint32_t n) {
                std::lock_guard<std::mutex> lk(mtx);
                r.batches = n; r.front_ended = true;
                arrived.notify_all();
            };
            r.link.wait_for_last = [&] {
                std::unique_lock<std::mutex> lk(mtx);
                arrived.wait(lk, [&] { for (const Run& o : runs) { if (&o == &r) break; if (!o.ended) return false; } return true; });
            };
            r.thread = std::thread([&] {
                const int rc = run_units(r.job, daemon, &r.link, [&](DaemonRequest* q, bool large) {
                    std::lock_guard<std::mutex> lk(mtx);
                    const auto j = std::find_if(jobs.begin(), jobs.end(), [&](const UnitJob& j) { return j.large == large && j.from == &r; });
                    if (j != jobs.end()) j->reqs.push_back(q); else jobs.push_back({{q}, large, &r});
                    arrived.notify_all();
                });
                std::lock_guard<std::mutex> lk(mtx);
                r.rc = rc; r.ended = true;
                arrived.notify_all();
            });
        };
        std::unique_lock<std::mutex> lk(mtx);
        while (true) {
            if (!tasks.empty()) {
                Task* const t = tasks.front();
                tasks.pop_front();
                lk.unlock();
                (*t->f)();
                HIP_CHECK(hipStreamSynchronize(nullptr)); // others go on with it
                lk.lock();
                t->done = true;
                arrived.notify_all();
                continue;
            }
            for (Run& r : runs) if (r.ended && !r.seen) {
                r.seen = true;
                if (getenv("HIP_CC_DAEMON_LOG")) fprintf(stderr, "[DAEMON] %.0f ms: a run of %zu files has ended with %d\n", since(), r.job.reqs.size(), r.rc);
                if (r.rc == RC_NOT_ALIKE) group(r.job.reqs, jobs);
            }
            const bool idle = runs.empty() || runs.back().ended;
            if (idle || runs.back().front_ended) {
                if (const auto j = std::find_if(jobs.begin(), jobs.end(), here); j != jobs.end()) {
                    UnitJob job = std::move(*j);
                    jobs.erase(j);
                    start(std::move(job));
                    continue;
                }
                auto fits = [&](const std::unique_ptr<DaemonRequest>& r) { return r->cmd == DCMD_COMPILE && r->may_merge() && !r->is_assembly() && same_place(*r, first); };
                const size_t n = stopping ? 0u : (size_t)std::count_if(queue.begin(), queue.end(), fits), full = daemon.units();
                if (n) {
                    if (n < full && !idle) { // while the back end has something to do, more can come
                        const size_t before = queue.size();
                        arrived.wait_for(lk, std::chrono::milliseconds(10), [&] { return !tasks.empty() || queue.size() >= before + full - n; });
                        if (!tasks.empty() || queue.size() > before) continue;
                    }
                    std::vector<DaemonRequest*> fresh;
                    const size_t take = whole_batches(n);
                    for (auto& r : queue) if (fresh.size() < take && fits(r)) { fresh.push_back(r.get()); work.push_back(std::move(r)); }
                    queue.erase(std::remove(queue.begin(), queue.end(), nullptr), queue.end());
                    lk.unlock();
                    std::deque<UnitJob> more;
                    read_and_group(std::move(fresh), more);
                    lk.lock();
                    std::move(more.begin(), more.end(), std::back_inserter(jobs));
                    continue;
                }
                if (std::all_of(runs.begin(), runs.end(), [](const Run& r) { return r.ended; })) break;
            }
            arrived.wait(lk);
        }
        lk.unlock();
        for (Run& r : runs) r.thread.join();
        return 0;
    };

    while (true) {
        std::vector<std::unique_ptr<DaemonRequest>> work;
        bool stop;
        lap();
        {
            std::unique_lock<std::mutex> g(mtx);
            if (!arrived.wait_for(g, std::chrono::milliseconds(500), [&] { return !queue.empty(); })) {
                g.unlock();
                daemon.release_if_much();
                g.lock();
                arrived.wait(g, [&] { return !queue.empty(); });
            }
            // `make -j` starts many commands at once. As long as more keep coming, it pays to wait for them, until the GPU has enough to do.
            const size_t enough = daemon.units();
            for (size_t seen = 0; queue.size() > seen && !stopping && queue.size() < enough && queue.back()->may_merge(); ) {
                const auto quiet = std::chrono::milliseconds(seen == 0 && queue.size() == 1 ? 2 : 25);
                seen = queue.size();
                arrived.wait_for(g, quiet, [&] { return queue.size() > seen + 64u || stopping; });
            }
            const size_t take = stopping ? queue.size() : whole_batches(queue.size());
            while (work.size() < take) { work.push_back(std::move(queue.front())); queue.pop_front(); }
            stop = stopping;
        }
        const double wait_ms = lap();
        std::string out_s, err_s;
        // Merge what can be merged. What fails there is done again below, on its own.
        std::deque<UnitJob> jobs;
        std::vector<DaemonRequest*> mergeable;
        for (auto& r : work) if (r->cmd == DCMD_COMPILE && r->may_merge()) mergeable.push_back(r.get());
        read_and_group(std::move(mergeable), jobs);
        const double parse_ms = lap();
        size_t num_groups = 0;
        while (!jobs.empty()) {
            const DaemonRequest& first = *jobs[0].reqs[0];
            const bool assembly = first.is_assembly();
            if (jobs[0].reqs.size() < 2 && !assembly) { jobs.pop_front(); continue; }
            run_for(first, [&] {
                GpuLock lock;
                if (!assembly) return run_chain(jobs, work);
                const UnitJob job = std::move(jobs.front());
                jobs.pop_front();
                if (run_units(job, daemon, nullptr, {}) == RC_NOT_ALIKE) group(job.reqs, jobs);
                return 0;
            }, out_s, err_s);
            if (getenv("HIP_CC_DAEMON_LOG")) fprintf(stderr, "%s", err_s.c_str());
            num_groups++;
        }
        const double merged_ms = lap();
        auto alone_lap = lap;
        const size_t alone = (size_t)std::count_if(work.begin(), work.end(), [](const auto& r) { return r->fd >= 0 && r->cmd == DCMD_COMPILE; });
        for (auto& r : work) {
            if (r->fd < 0) continue; // answered
            if (r->cmd == DCMD_STOP) { r->answer(0, "", ""); continue; }
            if (r->is_assembly()) { r->answer((int)RC_WITHOUT_DAEMON, "", ""); continue; }
            std::vector<char*> cargv;
            for (auto& a : r->args) cargv.push_back(&a[0]);
            const int rc = run_for(*r, [&] {
                CliOpts opt;
                if (!parse_cli_opts((int)cargv.size(), cargv.data(), opt)) return cli_answer(opt);
                GpuLock lock;
                return run_compile_and_link(opt, &daemon);
            }, out_s, err_s);
            if (getenv("HIP_CC_DAEMON_LOG")) fprintf(stderr, "[DAEMON] %.0f ms alone: %s\n%s", alone_lap(), r->opt && !r->opt->inputs.empty() ? r->opt->inputs[0].c_str() : r->args.back().c_str(), err_s.c_str());
            r->answer(rc, out_s, err_s);
        }
        const double alone_ms = lap();
        if (getenv("HIP_CC_DAEMON_LOG")) fprintf(stderr, "[DAEMON] waited %.0f ms for %zu commands, options %.0f ms, %zu groups %.0f ms, %zu alone %.0f ms\n", wait_ms, work.size(), parse_ms, num_groups, merged_ms, alone, alone_ms);
        if (stop) break;
    }

    ::close(srv);
    ::unlink(sock_path.c_str());
    _exit(0);
}

static std::atomic<uint64_t> as_seq{0};

// Assembles the text of a file. False if that fails, and the last message says why.
static bool assemble(const std::string& text, const std::string& path, const CliOpts& opt, const std::string& obj, std::vector<std::string>& messages) {
    x86as::Assembler as;
    as.include_dirs = opt.inc_dirs;
    if (opt.lang.m32) as.start32();
    std::vector<uint8_t> out;
    std::string err;
    if (!(as.source(text, path) && as.finish(out))) err = as.error;
    else if (!write_text_file(obj, std::string(out.begin(), out.end()))) err = obj + ": error: can't write this file";
    messages.insert(messages.end(), as.warnings.begin(), as.warnings.end());
    if (!err.empty()) messages.push_back(err);
    return err.empty();
}

// Assembles the .s and .S files. The GPU preprocesses all .S files as one batch; assembling is up to host threads.
static int run_assemble(const CliOpts& opt, DaemonState* daemon, const std::vector<std::string>& objs) {
    const size_t n = opt.asm_inputs.size();
    std::vector<std::string> text(n);
    int rc = 0;
    CliOpts pp = opt;
    pp.asm_inputs.clear();
    pp.inputs.clear();
    pp.preprocess = true;
    pp.lang.assembler = true;
    pp.no_markers = pp.dump_macros = false;
    pp.defines.insert(pp.defines.begin(), "__ASSEMBLER__");
    std::vector<size_t> ids;
    for (size_t i = 0; i < n; i++) if (opt.asm_inputs[i].second) { pp.inputs.push_back(opt.asm_inputs[i].first); ids.push_back(i); }
    if (!ids.empty()) {
        std::vector<std::string> out(ids.size());
        pp.asm_text = &out;
        if (pp.deps && ids.size() == 1) {
            if (pp.dep_targets.empty()) pp.dep_targets.push_back(objs[ids[0]]);
            if (pp.dep_file.empty()) pp.dep_file = (has_suffix(objs[ids[0]], ".o") ? objs[ids[0]].substr(0, objs[ids[0]].size() - 2) : objs[ids[0]]) + ".d";
        }
        rc = run_compile(pp, daemon);
        for (size_t k = 0; k < ids.size(); k++) text[ids[k]] = std::move(out[k]);
    }
    if (rc) return rc;
    std::mutex msg;
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&]() {
        for (size_t i; (i = next.fetch_add(1)) < n;) {
            const std::string& path = opt.asm_inputs[i].first;
            std::vector<std::string> messages;
            bool readable = true;
            if (!opt.asm_inputs[i].second) {
                std::ifstream f(path, std::ios::binary);
                readable = (bool)f;
                if (!f) messages.push_back(path + ": error: can't read this file");
                text[i].assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }
            if (!readable || !assemble(text[i], path, opt, objs[i], messages)) { ok = false; ::unlink(objs[i].c_str()); }
            std::lock_guard<std::mutex> g(msg);
            for (const auto& m : messages) fprintf(stderr, "%s\n", m.c_str());
        }
    };
    std::vector<std::thread> ths;
    for (size_t t = 1; t < std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency())); t++) ths.emplace_back(work);
    work();
    for (auto& t : ths) t.join();
    return ok ? 0 : 1;
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon);

// Assembly files first, then everything else with their objects as further link inputs.
static int run_with_assembly(const CliOpts& opt, DaemonState* daemon) {
    CliOpts rest = opt;
    rest.asm_inputs.clear();
    // Prevent run_compile from calling _exit(0) before the rest is done
    const bool had_clean_exit = (getenv("HIP_CC_CLEAN_EXIT") != nullptr);
    if (!daemon && !had_clean_exit) setenv("HIP_CC_CLEAN_EXIT", "1", 1);
    int rc = 0;
    if (opt.preprocess || opt.deps_only) { // only .S files have anything to show
        rest.defines.insert(rest.defines.begin(), "__ASSEMBLER__");
        rest.lang.assembler = true;
        for (const auto& a : opt.asm_inputs) if (a.second) rest.inputs.push_back(a.first);
        if (!rest.inputs.empty()) rc = run_compile(rest, daemon);
    } else {
        const bool link = !opt.compile_only && opt.out_dir.empty() && opt.emit_archive.empty() && !has_suffix(opt.out_file, ".o");
        if (!opt.emit_archive.empty()) { fprintf(stderr, "hip-cc: error: --emit-archive doesn't take assembly files\n"); return 1; }
        const std::string tmp = "/tmp/hip_cc_as_" + std::to_string(::getpid()) + "_" + std::to_string(as_seq.fetch_add(1));
        if (link) std::filesystem::create_directories(tmp);
        else if (!opt.out_dir.empty()) std::filesystem::create_directories(opt.out_dir);
        std::unordered_map<std::string, int> stems;
        for (const auto& a : opt.asm_inputs) stems[fast_stem(a.first)]++;
        for (const auto& c : opt.inputs) stems[fast_stem(c)]++;
        std::vector<std::string> objs;
        for (size_t i = 0; i < opt.asm_inputs.size(); i++) {
            std::string full, rel;
            make_obj_names(opt.asm_inputs[i].first, link ? tmp : opt.out_dir, (uint32_t)i, stems[fast_stem(opt.asm_inputs[i].first)] > 1, full, rel);
            objs.push_back(!link && opt.out_dir.empty() && !opt.out_file.empty() && opt.asm_inputs.size() + opt.inputs.size() == 1 ? opt.out_file : full);
        }
        rc = run_assemble(opt, daemon, objs);
        if (link) rest.link_args.insert(rest.link_args.begin(), objs.begin(), objs.end());
        if (rc == 0 && (link || !rest.inputs.empty())) rc = run_compile_and_link(rest, daemon);
        std::error_code ec;
        if (link) std::filesystem::remove_all(tmp, ec);
    }
    if (!daemon && !had_clean_exit) { unsetenv("HIP_CC_CLEAN_EXIT"); fflush(nullptr); _exit(rc); }
    return rc;
}

// -S: compiles to objects and writes each as assembly.
static int run_to_assembly(const CliOpts& opt, DaemonState* daemon) {
    if (!opt.asm_inputs.empty()) { fprintf(stderr, "hip-cc: error: -S takes only C files\n"); return 1; }
    const std::string tmp = "/tmp/hip_cc_s_" + std::to_string(::getpid()) + "_" + std::to_string(as_seq.fetch_add(1));
    CliOpts c = opt;
    c.asm_out = false;
    c.compile_only = true;
    c.out_file.clear();
    c.out_dir = tmp;
    std::error_code ec;
    std::filesystem::create_directories(tmp, ec);
    // Prevent run_compile from calling _exit(0) before the text is written
    const bool had_clean_exit = (getenv("HIP_CC_CLEAN_EXIT") != nullptr);
    if (!daemon && !had_clean_exit) setenv("HIP_CC_CLEAN_EXIT", "1", 1);
    x86as::mark_strings = true;
    int rc = run_compile(c, daemon);
    x86as::mark_strings = false;
    std::unordered_map<std::string, int> stems;
    for (const auto& p : c.inputs) stems[fast_stem(p)]++;
    for (uint32_t i = 0; rc == 0 && i < c.inputs.size(); i++) {
        std::string full, rel, text, err;
        make_obj_names(c.inputs[i], tmp, i, stems[fast_stem(c.inputs[i])] > 1, full, rel);
        std::ifstream f(full, std::ios::binary);
        const std::string obj((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::string out = !opt.out_file.empty() && c.inputs.size() == 1 ? opt.out_file
                              : (opt.out_dir.empty() ? "" : opt.out_dir + "/") + rel.substr(0, rel.size() - 2) + ".s";
        if (!elf_text::write(obj, c.inputs[i], text, err)) { fprintf(stderr, "hip-cc: error: %s: %s\n", c.inputs[i].c_str(), err.c_str()); rc = 1; }
        else if (!write_text_file(out, text)) { fprintf(stderr, "hip-cc: error: can't write %s\n", out.c_str()); rc = 1; }
    }
    std::filesystem::remove_all(tmp, ec);
    if (!daemon && !had_clean_exit) { unsetenv("HIP_CC_CLEAN_EXIT"); fflush(nullptr); _exit(rc); }
    return rc;
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon) {
    if (opt.asm_out && !opt.preprocess && !opt.deps_only) return run_to_assembly(opt, daemon);
    if (!opt.asm_inputs.empty()) return run_with_assembly(opt, daemon);
    bool auto_link = !opt.compile_only && !opt.preprocess && !opt.deps_only && opt.out_dir.empty() && opt.emit_archive.empty() &&
                     !has_suffix(opt.out_file, ".o");
    if (!auto_link) {
        return run_compile(opt, daemon);
    }

    static std::atomic<uint64_t> link_seq{0};
    std::string tmp_dir = "/tmp/hip_cc_link_" + std::to_string(::getpid()) + "_" +
                          std::to_string(link_seq.fetch_add(1, std::memory_order_relaxed));
    CliOpts comp_opt = opt;
    comp_opt.compile_only = true;
    comp_opt.out_file.clear();
    comp_opt.out_dir = tmp_dir;

    // Prevent run_compile from calling _exit(0) before we invoke the linker
    bool had_clean_exit = (getenv("HIP_CC_CLEAN_EXIT") != nullptr);
    if (!daemon && !had_clean_exit) setenv("HIP_CC_CLEAN_EXIT", "1", 1);
    int rc = comp_opt.inputs.empty() ? 0 : run_compile(comp_opt, daemon);
    if (!daemon && !had_clean_exit) unsetenv("HIP_CC_CLEAN_EXIT");

    if (rc == 0) {
        std::unordered_map<std::string, int> stem_counts;
        for (const auto& p : comp_opt.inputs) stem_counts[fast_stem(p)]++;
        std::vector<std::string> objs;
        objs.reserve(comp_opt.inputs.size());
        for (uint32_t i = 0; i < (uint32_t)comp_opt.inputs.size(); i++) {
            std::string full, rel;
            make_obj_names(comp_opt.inputs[i], tmp_dir, i, stem_counts[fast_stem(comp_opt.inputs[i])] > 1, full, rel);
            objs.push_back(std::move(full));
        }

        std::string exe_out = opt.out_file.empty() ? "a.out" : opt.out_file;
        std::vector<std::string> args = std::move(objs);
        args.insert(args.end(), opt.link_args.begin(), opt.link_args.end());
        args.push_back("-o");
        args.push_back(exe_out);
        rc = gpu_link(args);
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    if (!daemon && !had_clean_exit) _exit(rc);
    return rc;
}

int main(int argc, char** argv) {
    // Check daemon / client / stop mode BEFORE any HIP initialization (client takes <0.5ms!)
    bool is_daemon = false, is_client = false, is_stop = false;
    std::string sock_path = default_daemon_sock();
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--daemon") is_daemon = true;
        else if (a == "--client") is_client = true;
        else if (a == "--daemon-stop") is_stop = true;
        else if (a == "--daemon-sock" && i + 1 < argc) sock_path = argv[++i];
    }
    if (!is_daemon && !is_stop && !is_client) {
        const char* env_d = getenv("HIP_CC_DAEMON");
        if (env_d && env_d[0] && env_d[0] != '0') is_client = true;
    }

    // Assembly is preprocessed by other rules, so the daemon's cached headers don't fit: without it.
    if (is_client && !is_stop) for (int i = 1; i < argc; i++) if (has_suffix(argv[i], ".s") || has_suffix(argv[i], ".S") || !strncmp(argv[i], "assembler", 9)) is_client = false;

    if (is_stop)   return run_daemon_client(argc, argv, sock_path, true);
    if (is_client) return run_daemon_client(argc, argv, sock_path, false);
    if (is_daemon) return run_daemon_server(sock_path);


    CliOpts opt;
    if (!parse_cli_opts(argc, argv, opt)) return cli_answer(opt);

    new GpuLock; // never deleted: the GPU is in use until the process is gone
    return run_compile_and_link(opt, nullptr);
}
