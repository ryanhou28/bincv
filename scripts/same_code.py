#!/usr/bin/env python3
"""same_code.py -- does a stale log's benchmark still compile to the code the log measured?

check_figure_staleness.py calls a log stale when any file under it changes. Many such
changes (a header split in two, a function moved) reach no instruction, and the figure
still describes the code. This script settles that by building, without timing anything:

  1. find the commit whose files have the hashes in the log's `# sources:` line;
  2. configure that commit and the working tree the same way, and compile the benchmark's
     own objects in each with the flags its build gives it;
  3. compare every function's instructions, and the constant tables they read.

If nothing differs it records the working tree's hashes in docs/reports/logs/same-code.txt,
and the gate accepts them beside the log's own. Everything else leaves the log stale: a
difference, a build that fails, a source no commit holds, a compiler for another machine.

    python3 scripts/same_code.py denoise-x86_64-launches.log -- -DCMAKE_CXX_COMPILER=g++-11

Everything after `--` goes to cmake for both trees. CUDA logs are refused: their kernels are
PTX, which this does not read.

NOT COMPARED: link layout (where the linker puts each function), the text of messages, and
code outside the benchmark's own objects, such as OpenCV and libc. The compiler is the one
given here, which may not be the one the log was taken with; the record names it.

--except FUNCTION=REASON accepts a difference in one function that no figure times, and the
record says so. --self-test checks the script on a small project of its own.
"""

import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import check_figure_staleness as gate

# a log's name says which machine it is from; the compiler has to build for that machine
MACHINES = {'x86_64': 'x86_64', 'aarch64': 'aarch64', 'cortex-m7': 'arm-none-eabi'}
COMPILED = gate.LINKED_EXTS + ('.hpp', '.h')


ABOUT = """\
# Logs whose source files changed but whose benchmark still compiles to the code they
# measured. Written by scripts/same_code.py; do not edit. An entry holds only while every
# file it lists has the hash it lists ("gone" for a file that no longer exists) and every
# other file has the log's own. Link layout was not compared, nor the text of messages.
"""


class Differs(Exception):
    """Why a log stays stale."""


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', **kw)
    if p.returncode:
        raise Differs('%s failed:\n%s' % (os.path.basename(cmd[0]), p.stderr[-1500:]))
    return p.stdout


# ---- the two trees -----------------------------------------------------------------

def measured_commit(sources, stamp, hashes={}):
    """The commit whose files are the ones the log recorded, the stamped one first."""
    def matches(rev):
        tree = {}
        for line in gate.git('ls-tree', '-r', rev).splitlines():
            meta, path = line.split('\t', 1)
            tree[path] = meta.split()[2]
        for path, want in sources.items():
            blob = tree.get(path)
            if blob is None:
                return False
            if blob not in hashes:
                hashes[blob] = gate.code_hash(gate.git('cat-file', 'blob', blob))
            if hashes[blob] != want:
                return False
        return True

    revs = gate.git('rev-parse', '--verify', '--quiet', stamp + '^{commit}').split() if stamp else []
    revs += gate.git('rev-list', 'HEAD').split() + gate.git('rev-list', '--all').split()
    for rev in dict.fromkeys(revs):
        if matches(rev):
            return rev
    raise Differs('no commit in this clone has the files the log recorded')


def check_out(rev, to):
    """`rev`, or the working tree when `rev` is None, copied to `to`."""
    os.makedirs(to)
    if rev:
        tar = subprocess.run(['git', '-C', gate.ROOT, 'archive', rev], capture_output=True, check=True)
        subprocess.run(['tar', '-x', '-C', to], input=tar.stdout, check=True)
        return
    for path in gate.git('ls-files', '-co', '--exclude-standard').splitlines():
        src = os.path.join(gate.ROOT, path)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(to, path)), exist_ok=True)
            shutil.copy(src, os.path.join(to, path))


def compile_target(tree, target, cmake_args):
    """Compile `target`'s own objects: ({unit: object}, compiler, the flags of its first unit)."""
    build = tree + '-build'
    if not os.path.isdir(build):
        run(['cmake', '-S', tree, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
             '-DBINCV_BUILD_TESTS=OFF', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'] + cmake_args)
    objects, compiler, flags = {}, '', []
    for entry in json.load(open(os.path.join(build, 'compile_commands.json'))):
        cmd = shlex.split(entry['command'])
        out = cmd.index('-o') + 1
        if '/%s.dir/' % target not in cmd[out]:
            continue
        unit = os.path.relpath(entry['file'], tree)
        obj = os.path.join(build, '%s-%s.o' % (target, unit.replace('/', '_')))
        # a tree's own path must not reach the code, through __FILE__ or a define
        cmd = [a.replace(tree, '/src') if a.startswith('-D') else a for a in cmd]
        cmd[out] = obj
        run(cmd + ['-ffile-prefix-map=%s=/src' % tree], cwd=entry['directory'])
        objects[unit] = obj
        if not compiler:
            compiler = cmd[0]
            flags = [a for a in cmd if a.startswith('-') and a not in ('-o', '-c', '-isystem')
                     and not a.startswith(('-I', '-W')) and '/src' not in a]
    if not objects:
        raise Differs('%s is not a target of this build' % target)
    return objects, compiler, flags


# ---- one object, as comparable text ------------------------------------------------

def read_object(objdump, path):
    """({function: [instruction]}, {data section: [content]}) with addresses taken out.

    A reference to a function or a table is written by name, so code that only moved reads
    the same. What cannot be resolved keeps its raw address, which can only make two
    objects differ that do not, never the reverse.
    """
    clone = lambda s: re.sub(r'\.(constprop|isra|part|cold|lto_priv)\.\d+', r'.\1', s)
    symbols, functions = {}, {}
    for line in run([objdump, '-t', path]).splitlines():
        m = re.match(r'([0-9a-f]+) (.{7}) (\S+)\t[0-9a-f]+ (?:\.hidden )?(.+)$', line)
        if m:
            symbols[m[4]] = (m[3], int(m[1], 16))
            if 'F' in m[2]:
                functions[(m[3], int(m[1], 16) & ~1 if 'arm' in objdump else int(m[1], 16))] = m[4]
    data, section = {}, None
    for line in run([objdump, '-s', path]).splitlines():
        m = re.match(r'Contents of section (\S+):', line)
        if m:
            section = m[1]
        elif section and line.startswith(' '):
            data.setdefault(section, []).append(line[1:].split('  ')[0].split(' ', 1)[1].replace(' ', ''))

    def target(kind, value):
        """A relocation's target, by name where it is a function, by value where a constant."""
        m = re.match(r'(.+?)([+-]0x[0-9a-f]+)?$', value)
        name, off = m[1], int(m[2] or '0', 16)
        section, base = (name, 0) if name in data or name.startswith(('.text', '.bss')) \
            else symbols.get(name, ('', 0)) if name.startswith('.L') else ('', 0)
        if not section:
            return clone(name) + (m[2] or '')
        pc = 4 if kind in ('R_X86_64_PC32', 'R_X86_64_PLT32') else 0
        at = base + off + pc
        if '.str' in section:
            return 'message'
        if (section, at) in functions:
            return clone(functions[(section, at)])
        size = re.search(r'\.cst(\d+)', section)
        if size:
            return 'constant ' + ''.join(data[section])[2 * at:2 * (at + int(size[1]))]
        return '%s%+d' % (clone(section), at)

    code, section, name, start = {}, '', '', 0
    relocs = {}
    for line in run([objdump, '-drzw', '--no-show-raw-insn', path]).splitlines():
        m = re.match(r'Disassembly of section (\S+):', line)
        if m:
            section = m[1]
            continue
        m = re.match(r'([0-9a-f]+) <(.*)>:$', line)
        if m:
            start, raw = int(m[1], 16), m[2]
            name, n = clone(raw), 2
            while name in code:
                name, n = '%s#%d' % (clone(raw), n), n + 1
            code[name] = []
            continue
        m = re.match(r'\s+[0-9a-f]+:\t([^\t]*)(?:\t([^\t]*))?(?:\t(.*))?$', line)
        if not m or not name:
            continue
        op, args, reloc = m[1].strip(), m[2] or '', m[3] or ''
        if re.match(r'[0-9a-f]+: R_', args):                    # no operands, only a relocation
            args, reloc = '', args + '\t' + reloc
        if re.match(r'(nop|xchg +%ax,%ax|data16|cs nop)', (op + ' ' + args)) and not reloc:
            continue                                            # padding
        args = re.sub(r'\s*(#|@|//) .*', '', args)
        found = re.search(r'(R_\w+)\s+(\S+)', reloc)
        if found:
            to = target(found[1], found[2])
            args = re.sub(r'[0-9a-f]+ <.*>', '', args)
            if op.startswith('.word') and to == 'message':
                args = ''                                       # Arm keeps the offset in the word
            args += ' -> %s %s' % (found[1], to)
        else:
            args = re.sub(r'([0-9a-f]+) <(.*?)(\+0x[0-9a-f]+)?>',
                          lambda q: '.%+d' % (int(q[1], 16) - start) if q[2] == raw
                          else clone(q[2]) + (q[3] or ''), args)
        code[name].append(re.sub(r'\s+', ' ', op + ' ' + args))

    section = None
    for line in run([objdump, '-r', path]).splitlines():
        m = re.match(r'RELOCATION RECORDS FOR \[(\S+)\]:', line)
        if m:
            section = m[1]
        m = re.match(r'([0-9a-f]+) (R_\w+)\s+(\S+)$', line)
        if m and section in data:
            relocs.setdefault(section, []).append('%s %s' % (m[1], target(m[2], m[3])))
    tables = {clone(s): data[s] + relocs.get(s, []) for s in data
              if re.match(r'\.(rodata|data|tdata|init_array)', s)
              and '.str' not in s and '.cst' not in s}
    return code, tables


def demangled(names):
    out = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True).stdout
    return dict(zip(names, out.splitlines()))


def compare_objects(objdump, old, new, excepted):
    """Raise Differs, or return (functions, instructions, excepted functions met)."""
    if sorted(old) != sorted(new):
        raise Differs('the benchmark links different files: %s' % sorted(set(old) ^ set(new)))
    functions, instructions, used, different = 0, 0, set(), []
    for unit in sorted(old):
        (a, ta), (b, tb) = read_object(objdump, old[unit]), read_object(objdump, new[unit])
        if not a and not ta:
            raise Differs('read no code from %s' % unit)
        names = demangled(sorted(set(a) | set(b)))
        for f in sorted(names):
            if a.get(f) == b.get(f):
                continue
            allowed = [e for e in excepted if re.search(r'(^|[ :])%s\(' % re.escape(e), names[f])]
            used.update(allowed)
            if not allowed:
                different.append('%s: %s instructions then, %s now' % (
                    names[f][:150], len(a[f]) if f in a else 'no', len(b[f]) if f in b else 'no'))
        different += ['%s: %s' % (unit, s) for s in sorted(set(ta) | set(tb)) if ta.get(s) != tb.get(s)]
        functions += len(b)
        instructions += sum(map(len, b.values()))
    if different:
        raise Differs('%d function(s) or table(s) differ:\n' % len(different) +
                      '\n'.join('      ' + d for d in different[:12]))
    return functions, instructions, used


# ---- one log -----------------------------------------------------------------------

def check(name, cmake_args, excepted, work, trees={}):
    """The same-code.txt entry for one log, or Differs."""
    head = gate.read_header(os.path.join(gate.LOGS, name))
    sources = gate.parse_sources(head.get('sources', ''))
    if not sources or not head.get('benchmark'):
        raise Differs('the log records no sources, or no benchmark')
    if 'cuda' in name:
        raise Differs('a CUDA log: this does not compare device code')
    machine = [MACHINES[m] for m in MACHINES if m in name]
    binary = head['benchmark'].split()[0]
    moved = gate.moved_files(sources, binary)
    if not moved:
        raise Differs('nothing under this log has changed')
    odd = [p for p in moved if not p.endswith(COMPILED)]
    if odd:
        raise Differs('changed, and not compiled: %s' % ', '.join(odd))
    if binary.endswith('.sh'):
        script = next(p for p in sources if p.endswith(os.path.basename(binary)))
        targets = [t for t in sorted(set(gate.WRAPPED_RE.findall(gate._text(script))))
                   if gate.benchmark_source(t)]
    else:
        targets = [os.path.basename(binary)]

    rev = measured_commit(sources, head.get('commit', '').split(' ')[0])
    for r in (rev, None):
        if r not in trees:
            trees[r] = os.path.join(work, (r or 'working-tree')[:12])
            check_out(r, trees[r])
    functions = instructions = 0
    used = set()
    for t in targets:
        old, _, old_flags = compile_target(trees[rev], t, cmake_args)
        new, compiler, flags = compile_target(trees[None], t, cmake_args)
        if machine and not run([compiler, '-dumpmachine']).startswith(machine[0]):
            raise Differs('%s does not build for the machine in the log\'s name' % compiler)
        objdump = run([compiler, '-print-prog-name=objdump']).strip()
        f, i, u = compare_objects(objdump, old, new, excepted)
        functions, instructions, used = functions + f, instructions + i, used | u
    fields = [('log', name),
              ('measured', '%s, sources %s' % (rev[:12], gate.sources_id(sources))),
              ('compared', '%s, %d functions, %d instructions; link layout not checked' % (
                  datetime.date.today(), functions, instructions)),
              ('compiler', run([compiler, '--version']).splitlines()[0]),
              ('flags', ' '.join(flags) + ''.join(
                  '; %s %s' % (when, ' '.join(only)) for when, only in (
                      ('only now:', [f for f in flags if f not in old_flags]),
                      ('only then:', [f for f in old_flags if f not in flags])) if only))]
    fields += [('except', '%s: %s' % (e, excepted[e])) for e in sorted(used)]
    fields += [('files', ' '.join('%s=%s' % kv for kv in sorted(moved.items())))]
    return fields


def record(entries):
    """Put `entries` into same-code.txt, in place of earlier ones for the same logs."""
    kept = gate.load_same_code()
    kept.update({dict(e)['log']: e for e in entries})
    with open(gate.SAME_CODE, 'w') as fh:
        fh.write(ABOUT)
        for name in sorted(kept):
            fh.write('\n' + ''.join('%-10s%s\n' % (k + ':', v) for k, v in kept[name]))


# ---- self-test ---------------------------------------------------------------------

def self_test():
    """A three-file project: which edits pass and which fail."""
    kernel = 'inline int kernel(int x) { return x * 5 + 1; }\n'
    tmp = tempfile.mkdtemp(prefix='same-code-test-')
    gate.ROOT, gate.LOGS = tmp, os.path.join(tmp, 'logs')
    gate.SAME_CODE = os.path.join(gate.LOGS, 'same-code.txt')

    def write(path, text):
        os.makedirs(os.path.dirname(os.path.join(tmp, path)), exist_ok=True)
        open(os.path.join(tmp, path), 'w').write(text)

    def verdict(label, want):
        with tempfile.TemporaryDirectory(prefix='same-code-') as work:
            try:
                record([check('toy.log', [], {}, work, {})])
                got = gate.classify(os.path.join(gate.LOGS, 'toy.log'))[0]
            except Differs as why:
                got = 'stale: %s' % str(why).splitlines()[0]
        ok = got.startswith(want)
        print('  %s  %-44s %s' % ('ok  ' if ok else 'FAIL', label, got))
        return ok

    try:
        write('CMakeLists.txt', 'cmake_minimum_required(VERSION 3.16)\nproject(toy CXX)\n'
              'add_executable(toy benchmark/toy.cpp)\ntarget_include_directories(toy PRIVATE include)\n')
        write('benchmark/toy.cpp', '#include "kernel.hpp"\n'
              'int main(int argc, char**) { return kernel(argc); }\n')
        write('include/kernel.hpp', kernel)
        for cmd in (['init', '-q'], ['add', '-A'],
                    ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'measured']):
            subprocess.run(['git', '-C', tmp] + cmd, check=True)
        header = '# benchmark: build/toy\n# commit:   none\n# sources:  %s\nrow 1\n'
        write('logs/toy.log', header % gate.sources_line('toy'))
        ok = []
        # a comment never makes a log stale, so this edit moves code around one as well
        write('include/kernel.hpp', '// moved\nnamespace n { struct Unused; }\n' + kernel)
        ok.append(verdict('a comment and a declaration', 'fresh'))
        write('include/kernel.hpp', '// another comment\nnamespace n { struct Unused; }\n' + kernel)
        ok.append(gate.classify(os.path.join(gate.LOGS, 'toy.log'))[0] == 'fresh')
        print('  %s  a comment edit after the record stays fresh' % ('ok  ' if ok[-1] else 'FAIL'))
        write('include/kernel.hpp', kernel.replace('+ 1', '+ 2'))
        ok.append(gate.classify(os.path.join(gate.LOGS, 'toy.log'))[0] == 'stale')
        print('  %s  the record does not cover a later change' % ('ok  ' if ok[-1] else 'FAIL'))
        ok.append(verdict('one instruction changed', 'stale: 1 function'))
        write('include/kernel.hpp', kernel + '#error no\n')
        ok.append(verdict('a tree that does not build', 'stale: '))
        write('include/kernel.hpp', kernel + 'struct S;\n')
        write('logs/toy.log', header % re.sub(r'(kernel.hpp)=\w+', r'\1=000000000000',
                                              gate.sources_line('toy')))
        ok.append(verdict('a source no commit holds', 'stale: no commit'))
        return 0 if all(ok) else 1
    finally:
        shutil.rmtree(tmp)


def main():
    argv, cmake_args = sys.argv[1:], []
    if '--' in argv:
        argv, cmake_args = argv[:argv.index('--')], argv[argv.index('--') + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 epilog='Arguments after -- go to cmake, for both trees.')
    ap.add_argument('logs', nargs='*', metavar='LOG', help='a stale log in docs/reports/logs')
    ap.add_argument('--except', dest='excepted', action='append', default=[],
                    metavar='FUNCTION=REASON',
                    help='accept a difference in this function, which no figure times')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.logs or any('=' not in e for e in args.excepted):
        ap.error('name a log, and give every --except a reason')
    excepted = dict(e.split('=', 1) for e in args.excepted)
    entries, failed = [], 0
    with tempfile.TemporaryDirectory(prefix='same-code-') as work:
        for name in map(os.path.basename, args.logs):
            try:
                entries.append(check(name, cmake_args, excepted, work))
                print('same code   %s (%s)' % (name, dict(entries[-1])['compared']), flush=True)
            except Differs as why:
                failed += 1
                print('STAYS STALE %s\n    %s' % (name, why), flush=True)
    if entries:
        record(entries)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
