---@diagnostic disable: undefined-global
-- premake5.lua — build description for ccsimd
--
-- Generators:
--   premake5 gmake            Linux / FreeBSD / MinGW / clang (GNU make)
--   premake5 vs2022           Windows (MSVC, Win32/x64/ARM64)
--   premake5 --cc=mingw gmake Windows MinGW
--   premake5 --cc=clang gmake Windows clang (GNU-style) or Linux clang
--
-- Platform matrix: x86 / x86_64 / ARM64, across Windows, Linux and FreeBSD.
-- ccsimd itself selects the SIMD backend from the compiler macros; the flags
-- below only make sure the intended ISA is enabled for x86.

workspace "ccsimd"
    configurations { "Release", "Debug", "Asan", "Scalar" }
    platforms { "x86", "x86_64", "ARM64" }
    location "build"
    language "C"
    cdialect "C11"
    warnings "Extra"

project "test"
    kind "ConsoleApp"
    files { "test.c", "ccsimd.h" }
    includedirs { "." }
    targetdir "bin/%{cfg.buildcfg}_%{cfg.platform}"
    targetname "ccsimd-test"

-- Architecture mapping (VS: Win32 / x64 / ARM64; gmake: -m32/-m64).
filter "platforms:x86"
    architecture "x86"
filter "platforms:x86_64"
    architecture "x86_64"
filter "platforms:ARM64"
    architecture "ARM64"

-- Configurations
filter { "configurations:Release" }
    optimize "Speed"
    defines { "NDEBUG" }

filter { "configurations:Debug" }
    optimize "Debug"
    symbols "On"

filter { "configurations:Scalar" }
    optimize "Speed"
    defines { "NDEBUG", "CCSIMD_FORCE_SCALAR" }

-- x86 ISA flags.  The header requires SSE4.1 for the x86 backend.  MSVC has
-- no /arch:SSE4.1, so /arch:AVX is used (it also defines __AVX__, which makes
-- the header pick the x86 path); GCC/Clang/MinGW use -msse4.1.  ARM64 needs
-- no flag: NEON is baseline.
local is_vs = _ACTION and _ACTION:sub(1, 2) == "vs"

if is_vs then
    filter { "configurations:Asan" }
        optimize "Off"
        symbols "On"
        buildoptions { "/fsanitize=address" }

    filter { "system:windows", "platforms:x86" }
        buildoptions { "/arch:AVX" }
    filter { "system:windows", "platforms:x86_64" }
        buildoptions { "/arch:AVX" }
else
    filter { "configurations:Asan" }
        optimize "Off"
        symbols "On"
        buildoptions { "-fsanitize=address,undefined", "-fno-sanitize-recover=all" }
        linkoptions { "-fsanitize=address,undefined" }

    filter { "system:windows", "platforms:x86" }
        buildoptions { "-msse4.1", "-mfpmath=sse" }
    filter { "system:windows", "platforms:x86_64" }
        buildoptions { "-msse4.1" }
end

filter { "system:linux or bsd", "platforms:x86" }
    buildoptions { "-msse4.1", "-mfpmath=sse" }
filter { "system:linux or bsd", "platforms:x86_64" }
    buildoptions { "-msse4.1" }
