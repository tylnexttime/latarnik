"""A stage: it holds some blocks of the model and answers one coordinator.

It accepts one address, answers numbers with numbers, runs nothing from the wire, and stops when its time is over.
It has no password and no encryption. It is made for a home network you trust, and nothing else.
"""
import os
import queue
import socket
import threading
import time

import numpy as np

from .wire import BYE, HEADER, HELLO, HELLO_BYTES, PROTOCOL, ROWS, TOKENS, receive, send, tune


def serve(model, address, allow, seconds, about="", idle=900, say=print, ready=None):
    """Answer coordinators from `allow` on `address` until `seconds` are over."""
    end = time.time() + seconds
    with socket.socket() as door:
        # On Windows SO_REUSEADDR would let a second program take the same port. SO_EXCLUSIVEADDRUSE forbids it.
        door.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
        door.bind(address)
        door.listen(1)
        door.settimeout(0.5)
        say(f"ready on {door.getsockname()[0]}:{door.getsockname()[1]} for {allow}, {about}")
        if ready:
            ready(door.getsockname())
        while time.time() < end:
            try:
                guest, who = door.accept()
            except socket.timeout:
                continue
            with guest:
                if who[0] != allow:
                    say(f"refused {who[0]}")
                    continue
                guest.settimeout(None)
                tune(guest)
                try:
                    _session(model, guest, end, idle, about, say)
                except Exception as problem:   # a bad guest ends the visit, not the stage
                    say(f"the visit ended: {problem!r}")
                finally:
                    model.rewind(0)   # the next guest finds nothing of this text
                    try:
                        guest.shutdown(socket.SHUT_RDWR)   # tells the other side, and wakes our own reader
                    except OSError:
                        pass


def _session(model, guest, end, idle, about, say):
    takes = TOKENS if model.takes == "tokens" else ROWS
    work, newest, gone = queue.Queue(1024 if takes == TOKENS else 32), [0], threading.Event()
    row = 4 if takes == TOKENS else 4 * model.width

    def put(item):
        while not gone.is_set():
            try:
                return work.put(item, timeout=1)
            except queue.Full:
                pass

    def read():
        why = ""
        try:
            while True:
                op, _, epoch, position, count = HEADER.unpack(receive(guest, HEADER.size))
                if op == BYE:
                    break
                if op != takes or not 1 <= count <= model.batch or position + count > model.context:
                    why = f"a message that makes no sense here: operation {op}, count {count}, position {position}"
                    break
                payload = receive(guest, row * count)
                newest[0] = max(newest[0], epoch)
                put((epoch, position, count, payload))
        except (EOFError, OSError, MemoryError) as problem:
            why = repr(problem)
        put((None, 0, 0, why))

    threading.Thread(target=read, daemon=True).start()
    done = dict(batches=0, words=0, skipped=0, seconds=0.0)
    waiting, quiet = None, time.time()
    try:
        send(guest, HELLO, PROTOCOL, model.width, 0, about.encode()[:HELLO_BYTES].ljust(HELLO_BYTES, b"\0"))
        while True:
            if waiting is None:
                try:
                    waiting, quiet = work.get(timeout=0.5), time.time()
                except queue.Empty:
                    if time.time() > end or time.time() - quiet > idle:
                        return say("the visit is over: out of time")
                    continue
            (epoch, position, count, payload), waiting = waiting, None
            if epoch is None:
                return payload and say(f"the visit ended: {payload}")
            if epoch < newest[0]:   # a newer truth has arrived: do not compute the past
                done["skipped"] += 1
                continue
            while count < model.batch and not work.empty():   # take everything that waits in the tray as one batch
                waiting = work.get()
                e, p, c, more = waiting
                if e != epoch or p != position + count or count + c > model.batch:
                    break
                count, payload, waiting = count + c, payload + more, None
            if epoch < newest[0]:
                done["skipped"] += 1
                continue
            x = np.frombuffer(payload, np.int32) if takes == TOKENS else np.frombuffer(payload, np.float32).reshape(count, model.width)
            started = time.perf_counter()
            rows = model.run(x, position).tobytes()
            took = time.perf_counter() - started
            done["batches"] += 1
            done["words"] += count
            done["seconds"] += took
            send(guest, ROWS, epoch, position, count, rows, note=min(int(took * 1e5), 65535))   # note: time in 10 us
    finally:
        gone.set()
        say(f"visit: {done['batches']} batches, {done['words']} words, {done['skipped']} skipped, {done['seconds']:.1f} s of work")


def leave_at(end):
    """A promise that does not depend on anything else going well."""
    def watch():
        while time.time() < end + 30:
            time.sleep(1)
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()
