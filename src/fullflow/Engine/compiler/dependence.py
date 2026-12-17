"""Which slots each value stored by a piece of compiled code depends on.

Components can form a loop while the values they compute do not: one output
of a component feeds another component whose result comes back to a different
output. Following the compiled code shows which reads each store depends on,
through arithmetic, temporary arrays, loops and branches.
"""

from __future__ import annotations

from llvmlite import ir


class Opaque(Exception):
    """The code does something this analysis does not follow."""


_EXIT = object()
_CONSTANT = ("constant",)


def stored_dependencies(code, mark, read_log, pointers, slot_at):
    """{stored slot key: keys of slots its value depends on} for code emitted since ``mark``.

    ``read_log`` holds the keys the code reads before storing to them,
    ``pointers`` maps buffer names to the loads of their addresses, and
    ``slot_at(offset)`` gives the key of the values slot holding ``offset``.
    """
    return _Analysis(code, mark, read_log, pointers, slot_at).run()


class _Analysis:
    def __init__(self, code, mark, read_log, pointers, slot_at):
        count, block, length, _ = mark
        self.code = code
        self.blocks = [block] + list(code.function.blocks[count:])
        self.first = {block: length}
        self.region = []
        for item in self.blocks:
            self.region.extend(item.instructions[self.first.get(item, 0):])
        self.inside = set(map(id, self.region))
        self.read_log = frozenset(read_log)
        self.buffers = {id(load): name for name, load in pointers.items()}
        self.slot_at = slot_at
        self.taint = {}
        self.memory = {}          # alloca or values slot key -> taint of what was stored there
        self.objects = {}         # id(pointer) -> {(object, offset or None)}
        self.outside_stores = self._outside_stores()

    # ---- Pointers --------------------------------------------------------------
    def resolve(self, pointer):
        """{(object, element offset or None, exact)} that ``pointer`` may point into.

        After a runtime index the offset is where the indexed array starts.
        """
        found = self.objects.get(id(pointer))
        if found is None:
            self.objects[id(pointer)] = set()     # a pointer loop resolves to its other inputs
            found = self._resolve(pointer)
            self.objects[id(pointer)] = found
        return found

    def _resolve(self, pointer):
        if id(pointer) in self.buffers:
            return {(self.buffers[id(pointer)], 0, True)}
        if isinstance(pointer, (ir.GlobalVariable, ir.Constant)):
            return {(_CONSTANT, None, False)}
        if isinstance(pointer, ir.AllocaInstr):
            return {(pointer, 0, True)}
        if isinstance(pointer, ir.CastInstr):
            if pointer.opname == "bitcast":
                return self.resolve(pointer.operands[0])
            if pointer.opname == "inttoptr" and isinstance(pointer.operands[0], ir.Constant):
                return {(_CONSTANT, None, False)}
            raise Opaque(pointer.opname)
        if isinstance(pointer, ir.GEPInstr):
            indices = pointer.indices
            step = None
            if len(indices) == 1:
                step = indices[0]
            elif (len(indices) == 2 and isinstance(indices[0], ir.Constant) and indices[0].constant == 0
                  and isinstance(pointer.pointer.type.pointee, ir.ArrayType)):
                step = indices[1]
            else:
                raise Opaque("gep")
            if not isinstance(step, ir.Constant):
                return {(base, offset, False) for base, offset, _ in self.resolve(pointer.pointer)}
            return {(base, None if offset is None else offset + step.constant, exact)
                    for base, offset, exact in self.resolve(pointer.pointer)}
        if isinstance(pointer, ir.PhiInstr):
            return set().union(*(self.resolve(value) for value, _ in pointer.incomings))
        if isinstance(pointer, ir.SelectInstr):
            return self.resolve(pointer.operands[1]) | self.resolve(pointer.operands[2])
        if isinstance(pointer, ir.LoadInstr) and isinstance(pointer.operands[0], ir.GlobalVariable):
            return {(_CONSTANT, None, False)}      # the address of a constant array
        if isinstance(pointer, ir.LoadInstr):
            raise Opaque("a pointer loaded from memory")
        raise Opaque(type(pointer).__name__)

    def places(self, pointer):
        """Memory places behind ``pointer``: allocas, values slot keys, or nothing for constants."""
        places = set()
        for base, offset, _ in self.resolve(pointer):
            if base is _CONSTANT or base in ("previous", "second", "scalars", "x"):
                continue
            if base == "values":
                if offset is None:
                    raise Opaque("a values address without a fixed start")
                places.add(("slot", self.slot_at(offset)))
            elif isinstance(base, ir.AllocaInstr):
                places.add(("local", id(base)))
            else:
                raise Opaque(f"the {base} buffer")
        return places

    def _outside_stores(self):
        """Local places stored to before the region: what they hold is taken to depend on every read."""
        places = set()
        for block in self.code.function.blocks:
            start = self.first.get(block)
            items = block.instructions if start is None else block.instructions[:start]
            if start is None and block in self.blocks:
                continue
            for item in items:
                if isinstance(item, ir.StoreInstr) and item.operands[1].type.pointee == ir.DoubleType():
                    try:
                        places |= {place for place in self.places(item.operands[1]) if place[0] == "local"}
                    except Opaque:
                        pass
                elif isinstance(item, ir.CallInstr):
                    for argument in item.args:
                        if isinstance(argument.type, ir.PointerType):
                            try:
                                places |= {p for p in self.places(argument) if p[0] == "local"}
                            except Opaque:
                                pass
        return places

    # ---- Values ----------------------------------------------------------------
    def value(self, item):
        """Taint of an operand."""
        if isinstance(item, (ir.Constant, ir.Block, ir.Function, ir.GlobalVariable)) or item is None:
            return frozenset()
        if id(item) in self.inside:
            return self.taint.get(id(item), frozenset())
        if isinstance(item.type, ir.PointerType):
            if any(not exact and base is not _CONSTANT for base, _, exact in self.resolve(item)):
                return self.read_log
            return frozenset()
        if isinstance(item, ir.Argument):
            return frozenset()
        # A number computed before the region.
        return self.read_log

    def held(self, place):
        taint = self.memory.get(place, frozenset())
        if place[0] == "slot":
            if place[1] in self.read_log:
                taint = taint | {place[1]}
        elif place in self.outside_stores:
            taint = taint | self.read_log
        return taint

    def store(self, place, taint):
        old = self.memory.get(place, frozenset())
        if not taint <= old:
            self.memory[place] = old | taint
            self.changed = True

    # ---- Control ---------------------------------------------------------------
    def _successors(self):
        error = self.code.error_block
        stops = {error}
        for block in self.code.function.blocks:
            term = block.terminator
            if isinstance(term, ir.Branch) and not isinstance(term, ir.ConditionalBranch) and term.operands[0] is error:
                stops.add(block)
        inside = set(self.blocks)
        successors = {}
        for block in self.blocks:
            term = block.terminator
            if term is None or isinstance(term, ir.Ret):
                targets = [_EXIT]
            elif isinstance(term, ir.Unreachable):
                targets = []
            elif isinstance(term, ir.ConditionalBranch):
                targets = list(term.operands[1:3])
            elif isinstance(term, ir.SwitchInstr):
                targets = [term.default] + [target for _, target in term.cases]
            elif isinstance(term, ir.Branch):
                targets = [term.operands[0]]
            else:
                raise Opaque(type(term).__name__)
            kept = []
            for target in targets:
                if target in stops:
                    continue
                target = target if target is _EXIT or target in inside else _EXIT
                if target not in kept:
                    kept.append(target)
            successors[block] = kept
        return successors

    def _controls(self):
        """{block: blocks whose branch decides whether it runs}."""
        successors = self._successors()
        nodes = list(self.blocks) + [_EXIT]
        # Post-dominators by repeated intersection, over the reversed order.
        everything = frozenset(nodes)
        post = {node: everything for node in nodes}
        post[_EXIT] = frozenset([_EXIT])
        changed = True
        while changed:
            changed = False
            for node in reversed(self.blocks):
                targets = successors[node]
                if targets:
                    common = frozenset.intersection(*(post[t] for t in targets))
                else:
                    common = frozenset()
                new = common | {node}
                if new != post[node]:
                    post[node] = new
                    changed = True
        controls = {block: set() for block in self.blocks}
        for block in self.blocks:
            targets = successors[block]
            if len(targets) < 2:
                continue
            strict = post[block] - {block}
            for target in targets:
                if target is _EXIT:
                    continue
                for node in post[target]:
                    if node is not _EXIT and node not in strict:
                        controls[node].add(block)
        return controls

    @staticmethod
    def condition(block):
        term = block.terminator
        if isinstance(term, ir.ConditionalBranch):
            return term.operands[0]
        if isinstance(term, ir.SwitchInstr):
            return term.value
        return None

    # ---- Propagation -----------------------------------------------------------
    def run(self):
        controls = self._controls()
        control = {block: frozenset() for block in self.blocks}
        stored = {}
        self.changed = True
        rounds = 0
        while self.changed:
            self.changed = False
            rounds += 1
            if rounds > 200:
                raise Opaque("taints did not settle")
            for block in self.blocks:
                taint = frozenset()
                for above in controls[block]:
                    taint = taint | self.value(self.condition(above)) | control[above]
                if taint != control[block]:
                    control[block] = taint
                    self.changed = True
            for block in self.blocks:
                here = control[block]
                for item in block.instructions[self.first.get(block, 0):]:
                    self.step(item, here, control, stored)
        return {key: set(taint) for key, taint in stored.items()}

    def set(self, item, taint):
        if taint != self.taint.get(id(item), frozenset()):
            self.taint[id(item)] = self.taint.get(id(item), frozenset()) | taint
            self.changed = True

    def step(self, item, here, control, stored):
        if isinstance(item, ir.LoadInstr):
            taint = self.value(item.operands[0])
            for place in self.places(item.operands[0]):
                taint = taint | self.held(place)
            self.set(item, taint)
        elif isinstance(item, ir.StoreInstr):
            value, pointer = item.operands
            taint = self.value(value) | self.value(pointer) | here
            for place in self.places(pointer):
                self.store(place, taint)
                if place[0] == "slot":
                    self._record(stored, place[1], taint)
        elif isinstance(item, ir.PhiInstr):
            taint = frozenset()
            for value, block in item.incomings:
                taint = taint | self.value(value)
                if block in control:
                    taint = taint | control[block] | self.value(self.condition(block))
            self.set(item, taint)
        elif isinstance(item, ir.CallInstr):
            self.call(item, here, stored)
        elif isinstance(item, (ir.Branch, ir.ConditionalBranch, ir.SwitchInstr, ir.Ret, ir.Unreachable)):
            pass
        elif isinstance(item, ir.AllocaInstr):
            pass
        else:
            taint = frozenset()
            for operand in item.operands:
                taint = taint | self.value(operand)
            self.set(item, taint)

    def _record(self, stored, key, taint):
        old = stored.get(key, frozenset())
        if not taint <= old:
            stored[key] = old | taint
            self.changed = True

    def call(self, item, here, stored):
        callee = item.callee
        name = callee.name if isinstance(callee, ir.Function) else ""
        arguments = list(item.args)
        if name.startswith("llvm.memset"):
            for place in self.places(arguments[0]):
                self.store(place, here)
                if place[0] == "slot":
                    self._record(stored, place[1], here)
            return
        if name.startswith("llvm.memcpy") or name.startswith("llvm.memmove"):
            taint = here | self.value(arguments[2])
            for place in self.places(arguments[1]):
                taint = taint | self.held(place)
            for place in self.places(arguments[0]):
                self.store(place, taint)
                if place[0] == "slot":
                    self._record(stored, place[1], taint)
            return
        if isinstance(callee, ir.Function) and callee.name == "python_step":
            raise Opaque("a Python step")
        # Any other call: its result and every array it is given depend on all it is given.
        taint = here | self.value(callee) if not isinstance(callee, ir.Function) else here
        pointed = []
        for argument in arguments:
            taint = taint | self.value(argument)
            if isinstance(argument.type, ir.PointerType):
                for place in self.places(argument):
                    taint = taint | self.held(place)
                    pointed.append(place)
        for place in pointed:
            self.store(place, taint)
            if place[0] == "slot":
                self._record(stored, place[1], taint)
        self.set(item, taint)


def one_pass_schedule(members):
    """Calls, by member position, after which every stored slot holds its settled value.

    ``members`` gives each member's {stored key: keys it depends on}. A call
    settles each slot whose inputs from the group have settled. Returns None
    when some value depends on itself.
    """
    writer = {}
    for index, stores in enumerate(members):
        for key in stores:
            if key in writer:
                return None
            writer[key] = index
    needs = [{key: set(depends) & writer.keys() for key, depends in stores.items()} for stores in members]
    for stores in needs:
        for key, depends in stores.items():
            if key in depends:
                return None
    settled, schedule = set(), []
    while len(settled) < len(writer):
        best = None
        for index, stores in enumerate(needs):
            ready = {key for key, depends in stores.items() if key not in settled and depends <= settled}
            if not ready:
                continue
            complete = all(key in settled or key in ready for key in stores)
            score = (complete, len(ready))
            if best is None or score > best[0]:
                best = (score, index, ready)
            if complete:
                break
        if best is None:
            return None
        _, index, ready = best
        schedule.append(index)
        settled |= ready
    return tuple(schedule)
