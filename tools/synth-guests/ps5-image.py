#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""Turns a guest that clang + ld.lld linked as a plain x86-64 shared object into a PS5 executable image, the form
SharpEmu's loader accepts (SelfLoader: ValidateElfHeader, ValidateDynamicTable, IsPs5ImportName).

The linker cannot emit PS5 names or tags, so build.sh calls this script twice:

  ps5-image.py prelink --objcopy LLVM_OBJCOPY --soname NAME OBJ...
      Finds the imports (symbols undefined in every object), looks each one up in IMPORTS, renames it in the objects
      to the PS5 form NID#<library id>#<module id> (llvm-objcopy --redefine-sym) and prints the linker flags that
      reserve one placeholder dynamic entry per PS5 tag: -soname NAME plus one --auxiliary=<name> per needed module,
      per import library and one for DT_SCE_SYMTABSZ. The placeholders put every name into .dynstr.
  ps5-image.py finish IMAGE
      Rewrites the dynamic table in place: the DT_SONAME / DT_AUXILIARY placeholders become DT_SCE_MODULE_INFO (this
      image), DT_SCE_NEEDED_MODULE and DT_SCE_IMPORT_LIB (one per module / library, value = id << 48 | version << 32 |
      .dynstr offset) and DT_SCE_SYMTABSZ, then sets e_type 0xFE10 (PS5 executable), EI_OSABI 9 (FreeBSD) and
      EI_ABIVERSION 2 (PS5). It checks that every undefined dynamic symbol is NID#lib#module with ids that name the
      table's entries, and that the table keeps the tags the loader requires.

Tag numbers are the PS5 (Prospero) ones that tools/re/pslib.py documents and the loader reads. Library names are the
LibraryName of the emulator's export for the NID ([SysAbiExport] in src/SharpEmu.Libs); the module is the system
module (.prx) that exports that library.
"""
import argparse
import re
import struct
import subprocess
import sys

# NID -> (export name, library, module); name and library as the emulator's export registry declares them. Every
# import a guest may use must be listed here: an unknown symbol is a build error (a compiler helper such as __udivti3
# would otherwise become an import no library exports).
LIBKERNEL = ("libKernel", "libkernel")
LIBSCEAGC = ("libSceAgc", "libSceAgc")
LIBSCEVIDEOOUT = ("libSceVideoOut", "libSceVideoOut")
LIBSCEAGCDRIVER = ("libSceAgcDriver", "libSceAgcDriver")
IMPORTS = {
    "6UgtwV+0zb4": ("scePthreadCreate", *LIBKERNEL),
    "onNY9Byn-W8": ("scePthreadJoin", *LIBKERNEL),
    "nsYoNRywwNg": ("scePthreadAttrInit", *LIBKERNEL),
    "UTXzJbWhhTE": ("scePthreadAttrSetstacksize", *LIBKERNEL),
    "3qxgM4ezETA": ("scePthreadAttrSetaffinity", *LIBKERNEL),
    "-Wreprtu0Qs": ("scePthreadAttrSetdetachstate", *LIBKERNEL),
    "EI-5-jlq2dE": ("scePthreadGetthreadid", *LIBKERNEL),
    "T72hz6ffq08": ("scePthreadYield", *LIBKERNEL),
    "F8bUHwAG284": ("scePthreadMutexattrInit", *LIBKERNEL),
    "iMp8QpE+XO4": ("scePthreadMutexattrSettype", *LIBKERNEL),
    "cmo1RIYva9o": ("scePthreadMutexInit", *LIBKERNEL),
    "9UK1vLZQft4": ("scePthreadMutexLock", *LIBKERNEL),
    "upoVrzMHFeE": ("scePthreadMutexTrylock", *LIBKERNEL),
    "tn3VlD0hG60": ("scePthreadMutexUnlock", *LIBKERNEL),
    "2Tb92quprl0": ("scePthreadCondInit", *LIBKERNEL),
    "WKAXJ4XBPQ4": ("scePthreadCondWait", *LIBKERNEL),
    "kDh-NfxgMtE": ("scePthreadCondSignal", *LIBKERNEL),
    "JGgj7Uvrl+A": ("scePthreadCondBroadcast", *LIBKERNEL),
    "BpFoboUJoZU": ("sceKernelCreateEventFlag", *LIBKERNEL),
    "IOnSvHzqu6A": ("sceKernelSetEventFlag", *LIBKERNEL),
    "7uhBFWRAS60": ("sceKernelClearEventFlag", *LIBKERNEL),
    "JTvBflhYazQ": ("sceKernelWaitEventFlag", *LIBKERNEL),
    "8mql9OcQnd4": ("sceKernelDeleteEventFlag", *LIBKERNEL),
    "1jfXLRVzisc": ("sceKernelUsleep", *LIBKERNEL),
    "4J2sUJmuHZQ": ("sceKernelGetProcessTime", *LIBKERNEL),
    "1j3S3n-tTW4": ("sceKernelGetTscFrequency", *LIBKERNEL),
    "FxVZqBAA7ks": ("_write", *LIBKERNEL),
    # SharpEmu's own NID (IdleNapExports.Nid; the registry names the export IdleNap, library libKernel): the import
    # DemonsSoulsIdleNapPatch adds, which jobpool's NAP=1 path calls the same way. No console library exports it.
    "SharpEmuNap": ("IdleNap", *LIBKERNEL),
    "ZvwO9euwYzc": ("sceAgcDcbSetCxRegistersIndirect", *LIBSCEAGC),
    "-HOOCn0JY48": ("sceAgcDcbSetShRegistersIndirect", *LIBSCEAGC),
    "hvUfkUIQcOE": ("sceAgcDcbSetUcRegistersIndirect", *LIBSCEAGC),
    "vcmNN+AAXnY": ("sceAgcSetCxRegIndirectPatchSetAddress", *LIBSCEAGC),
    "Qrj4c+61z4A": ("sceAgcSetShRegIndirectPatchSetAddress", *LIBSCEAGC),
    "6lNcCp+fxi4": ("sceAgcSetUcRegIndirectPatchSetAddress", *LIBSCEAGC),
    "d-6uF9sZDIU": ("sceAgcSetCxRegIndirectPatchAddRegisters", *LIBSCEAGC),
    "z2duB-hHQSM": ("sceAgcSetShRegIndirectPatchAddRegisters", *LIBSCEAGC),
    "vRoArM9zaIk": ("sceAgcSetUcRegIndirectPatchAddRegisters", *LIBSCEAGC),
    "whb1RL7K4Ss": ("sceAgcSetCxRegIndirectPatchSetNumRegisters", *LIBSCEAGC),
    "Yw0jKSqop+E": ("sceAgcDcbDrawIndexAuto", *LIBSCEAGC),
    "q88lQ+GP5Yk": ("sceAgcDcbDrawIndex", *LIBSCEAGC),
    # gpuflip: direct memory, the event queue and VideoOut.
    "rTXw65xmLIA": ("sceKernelAllocateDirectMemory", *LIBKERNEL),
    "L-Q3LEjIbgA": ("sceKernelMapDirectMemory", *LIBKERNEL),
    "pO96TwzOm5E": ("sceKernelGetDirectMemorySize", *LIBKERNEL),
    "D0OdFMjp46I": ("sceKernelCreateEqueue", *LIBKERNEL),
    "fzyMKs9kim0": ("sceKernelWaitEqueue", *LIBKERNEL),
    "jpFjmgAC5AE": ("sceKernelDeleteEqueue", *LIBKERNEL),
    "Up36PTk687E": ("sceVideoOutOpen", *LIBSCEVIDEOOUT),
    "uquVH4-Du78": ("sceVideoOutClose", *LIBSCEVIDEOOUT),
    "rKBUtgRrtbk": ("sceVideoOutRegisterBuffers2", *LIBSCEVIDEOOUT),
    "HXzjK9yI30k": ("sceVideoOutAddFlipEvent", *LIBSCEVIDEOOUT),
    "U46NwOiJpys": ("sceVideoOutSubmitFlip", *LIBSCEVIDEOOUT),
    "SbU3dwp80lQ": ("sceVideoOutGetFlipStatus", *LIBSCEVIDEOOUT),
    # gpuflip AGC=1: the DCB builders and the driver submit.
    "i1jyy49AjXU": ("sceAgcDcbWriteData", *LIBSCEAGC),
    "wr23dPKyWc0": ("sceAgcCbReleaseMem", *LIBSCEAGC),
    "UglJIZjGssM": ("sceAgcDriverSubmitDcb", *LIBSCEAGCDRIVER),
}

ID_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-"
NID_RE = re.compile(r"^[A-Za-z0-9+-]{11}$")
IMPORT_RE = re.compile(r"^([A-Za-z0-9+-]{11})#([A-Za-z0-9+-]+)#([A-Za-z0-9+-]+)$")

ET_PS5_EXECUTABLE = 0xFE10
ELFOSABI_FREEBSD = 9
PS5_ABI_VERSION = 2
PT_LOAD, PT_DYNAMIC = 1, 2
SHT_SYMTAB = 2
DT_NULL, DT_PLTRELSZ, DT_HASH, DT_STRTAB, DT_SYMTAB, DT_RELA, DT_STRSZ = 0, 2, 4, 5, 6, 7, 10
DT_SONAME, DT_PLTREL, DT_TEXTREL, DT_JMPREL, DT_AUXILIARY = 14, 20, 22, 23, 0x7FFFFFFD
DT_SCE_MODULE_INFO = 0x61000043
DT_SCE_NEEDED_MODULE = 0x61000045
DT_SCE_IMPORT_LIB = 0x61000049
DT_SCE_SYMTABSZ = 0x6100003F
# Version fields of the module / library entries (major.minor 1.1 and 1). Nothing in SharpEmu reads them.
MODULE_VERSION = (1 << 8) | 1
LIBRARY_VERSION = 1


def fail(message):
    sys.exit(f"ps5-image: {message}")


def encode_id(value):
    text = ""
    while True:
        text = ID_ALPHABET[value % 64] + text
        value //= 64
        if value == 0:
            return text


def decode_id(text):
    value = 0
    for c in text:
        value = value * 64 + ID_ALPHABET.index(c)
    return value


def plan(nids):
    """Library and module ids for a set of imported NIDs. Ids start at 1 (0 is this image's own module), in name order,
    so prelink and finish derive the same numbering from the same imports."""
    unknown = sorted(n for n in nids if n not in IMPORTS)
    if unknown:
        fail("imports with no entry in IMPORTS (a compiler helper, or a NID that needs its library added): "
             + " ".join(unknown))
    libraries = sorted({IMPORTS[n][1] for n in nids})
    modules = sorted({IMPORTS[n][2] for n in nids})
    library_ids = {name: i + 1 for i, name in enumerate(libraries)}
    module_ids = {name: i + 1 for i, name in enumerate(modules)}
    names = {n: f"{n}#{encode_id(library_ids[IMPORTS[n][1]])}#{encode_id(module_ids[IMPORTS[n][2]])}" for n in nids}
    return library_ids, module_ids, names


def object_symbols(path):
    """(defined, undefined) global symbol names of an ELF64 relocatable object."""
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF" or data[4] != 2:
        fail(f"{path}: not an ELF64 object")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    defined, undefined = set(), set()
    for _, sh_type, _, _, offset, size, link, _, _, entsize in sections:
        if sh_type != SHT_SYMTAB:
            continue
        str_offset = sections[link][4]
        for i in range(1, size // entsize):
            name_offset, info, _, shndx, _, _ = struct.unpack_from("<IBBHQQ", data, offset + i * entsize)
            if info >> 4 not in (1, 2):  # STB_GLOBAL, STB_WEAK
                continue
            name = data[str_offset + name_offset:data.index(b"\0", str_offset + name_offset)].decode()
            (undefined if shndx == 0 else defined).add(name)
    return defined, undefined


def prelink(args):
    defined, undefined = set(), set()
    for path in args.objects:
        d, u = object_symbols(path)
        defined |= d
        undefined |= u
    imports = undefined - defined
    bad = sorted(n for n in imports if not NID_RE.match(n))
    if bad:
        fail("undefined symbols that are not NIDs (they would become imports no library exports): " + " ".join(bad))
    library_ids, module_ids, names = plan(imports)
    renames = [f"--redefine-sym={n}={names[n]}" for n in sorted(imports)]
    for path in args.objects:
        subprocess.check_call([args.objcopy, *renames, path])
    flags = [f"-Wl,-soname,{args.soname}"]
    flags += [f"-Wl,--auxiliary={name}" for name in [*module_ids, *library_ids, args.soname]]
    print(" ".join(flags))


class Image:
    def __init__(self, path):
        self.path = path
        self.data = bytearray(open(path, "rb").read())
        d = self.data
        if d[:4] != b"\x7fELF" or d[4] != 2 or d[5] != 1:
            fail(f"{path}: not a little-endian ELF64 file")
        phoff, = struct.unpack_from("<Q", d, 0x20)
        phentsize, phnum = struct.unpack_from("<HH", d, 0x36)
        self.phdrs = [struct.unpack_from("<IIQQQQQQ", d, phoff + i * phentsize) for i in range(phnum)]
        dynamic = [p for p in self.phdrs if p[0] == PT_DYNAMIC]
        if len(dynamic) != 1:
            fail(f"{path}: expected one PT_DYNAMIC, found {len(dynamic)}")
        self.dyn_offset, self.dyn_slots = dynamic[0][2], dynamic[0][5] // 16
        self.entries = []
        for i in range(self.dyn_slots):
            tag, value = struct.unpack_from("<qQ", d, self.dyn_offset + i * 16)
            if tag == DT_NULL:
                break
            self.entries.append((tag, value))

    def tag(self, tag):
        values = [v for t, v in self.entries if t == tag]
        return values[0] if values else None

    def offset(self, vaddr):
        for p_type, _, offset, p_vaddr, _, filesz, _, _ in self.phdrs:
            if p_type == PT_LOAD and p_vaddr <= vaddr < p_vaddr + filesz:
                return vaddr - p_vaddr + offset
        fail(f"{self.path}: vaddr {vaddr:#x} is not file-backed")

    def string(self, name_offset):
        start = self.offset(self.tag(DT_STRTAB)) + name_offset
        return self.data[start:self.data.index(b"\0", start)].decode()

    def symbols(self):
        """(name, info, shndx) of every dynamic symbol; DT_HASH's nchain is the symbol count."""
        _, nchain = struct.unpack_from("<II", self.data, self.offset(self.tag(DT_HASH)))
        base = self.offset(self.tag(DT_SYMTAB))
        rows = []
        for i in range(nchain):
            name_offset, info, _, shndx, _, _ = struct.unpack_from("<IBBHQQ", self.data, base + i * 24)
            rows.append(((self.string(name_offset) if name_offset else ""), info, shndx))
        return rows


def finish(args):
    image = Image(args.image)
    for tag in (DT_STRTAB, DT_SYMTAB, DT_HASH, DT_RELA, DT_JMPREL):
        if image.tag(tag) is None:
            fail(f"{args.image}: the linker emitted no dynamic tag {tag:#x}, which the loader requires")
    if image.tag(DT_PLTREL) != DT_RELA or image.tag(DT_TEXTREL) is not None:
        fail(f"{args.image}: DT_PLTREL must be DT_RELA and DT_TEXTREL must be absent")
    for tag in (DT_SCE_MODULE_INFO, DT_SCE_NEEDED_MODULE, DT_SCE_IMPORT_LIB, DT_SCE_SYMTABSZ):
        if image.tag(tag) is not None:
            fail(f"{args.image}: already has tag {tag:#x} (finished twice?)")

    imports = {}
    symbols = image.symbols()
    for name, info, shndx in symbols:
        if not name or shndx != 0 or info >> 4 not in (1, 2):
            continue
        m = IMPORT_RE.match(name)
        if not m:
            fail(f"{args.image}: import '{name}' is not in the NID#library#module form (was it prelinked?)")
        imports[m.group(1)] = (decode_id(m.group(2)), decode_id(m.group(3)))
    library_ids, module_ids, names = plan(set(imports))
    for nid, (library_id, module_id) in sorted(imports.items()):
        _, library, module = IMPORTS[nid]
        if (library_id, module_id) != (library_ids[library], module_ids[module]):
            fail(f"{args.image}: import {nid} carries ids {library_id}/{module_id}, expected {library}/{module}")

    placeholders = [(t, v) for t, v in image.entries if t in (DT_SONAME, DT_AUXILIARY)]
    offsets = {image.string(v): v for _, v in placeholders}
    soname = image.string(image.tag(DT_SONAME)) if image.tag(DT_SONAME) is not None else fail("no DT_SONAME placeholder")
    for name in [*module_ids, *library_ids]:
        if name not in offsets:
            fail(f"{args.image}: no placeholder carries '{name}' (link with the flags prelink printed)")

    sce = [(DT_SCE_MODULE_INFO, MODULE_VERSION << 32 | offsets[soname])]
    sce += [(DT_SCE_NEEDED_MODULE, i << 48 | MODULE_VERSION << 32 | offsets[n]) for n, i in module_ids.items()]
    sce += [(DT_SCE_IMPORT_LIB, i << 48 | LIBRARY_VERSION << 32 | offsets[n]) for n, i in library_ids.items()]
    sce.append((DT_SCE_SYMTABSZ, len(symbols) * 24))
    entries = [(t, v) for t, v in image.entries if t not in (DT_SONAME, DT_AUXILIARY)] + sce
    if len(entries) + 1 > image.dyn_slots:
        fail(f"{args.image}: {len(entries)} dynamic entries do not fit {image.dyn_slots - 1} slots; add placeholders")
    for i in range(image.dyn_slots):
        tag, value = entries[i] if i < len(entries) else (DT_NULL, 0)
        struct.pack_into("<qQ", image.data, image.dyn_offset + i * 16, tag, value)

    image.data[7] = ELFOSABI_FREEBSD
    image.data[8] = PS5_ABI_VERSION
    struct.pack_into("<H", image.data, 0x10, ET_PS5_EXECUTABLE)
    with open(args.image, "wb") as f:
        f.write(image.data)
    print(f"{args.image}: PS5 executable, module {soname}, {len(imports)} imports; "
          + ", ".join(f"{n}={encode_id(i)}" for n, i in module_ids.items()) + " (modules); "
          + ", ".join(f"{n}={encode_id(i)}" for n, i in library_ids.items()) + " (libraries)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prelink")
    p.add_argument("--objcopy", required=True)
    p.add_argument("--soname", required=True)
    p.add_argument("objects", nargs="+")
    p.set_defaults(func=prelink)
    f = sub.add_parser("finish")
    f.add_argument("image")
    f.set_defaults(func=finish)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
