"""A stage: it holds some blocks of the model and answers one coordinator.

It accepts one address, answers numbers with numbers, runs nothing from the wire, and stops when its time is over.
It has no password and no encryption. It is made for a home network you trust, and nothing else.
"""
import errno
import os
import queue
import socket
import threading
import time

import numpy as np

from .wire import BYE, HEADER, HELLO, HELLO_BYTES, PROTOCOL, ROWS, TOKENS, receive, send, tune


def _open_door(address):
    door = socket.socket()
    try:
        # On Windows SO_REUSEADDR would let a second program take the same port. SO_EXCLUSIVEADDRUSE forbids it.
        door.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
        door.bind(address)
        return door
    except BaseException:
        door.close()
        raise


def try_door(address, patience=5):
    """A wrong address, or a stage that still runs in another window, should not cost the minutes that loading takes."""
    end = time.time() + patience
    while True:
        try:
            return _open_door(address).close()
        except OSError as problem:
            if problem.errno == errno.EADDRNOTAVAIL:
                raise RuntimeError(f"{address[0]} is not an address of this machine: look at --listen") from None
            if problem.errno != errno.EADDRINUSE:
                raise
            if time.time() > end:   # Windows needs a moment after the last program on this port has ended
                raise RuntimeError(f"port {address[1]} is taken: does `latarnik` still run in another window here?") from None
            time.sleep(0.2)


def serve(model, address, allow, seconds, about="", idle=900, say=print, ready=None, session=None):
    """Answer coordinators from `allow` on `address` until `seconds` are over. `session` is what one visit looks like."""
    end = time.time() + seconds
    with _open_door(address) as door:
        door.listen(8)
        door.settimeout(0.5)   # so that the doorkeeper notices when the door is closed
        say(f"ready on {door.getsockname()[0]}:{door.getsockname()[1]} for {allow}, {about}")
        if ready:
            ready(door.getsockname())
        guests = model.waiting = queue.Queue(4)   # from the one address that may come in. A visit may look whether somebody waits
        threading.Thread(target=_doorkeeper, args=(door, allow, guests, say), daemon=True).start()
        while time.time() < end:
            try:
                guest = guests.get(timeout=0.5)
            except queue.Empty:
                continue
            with guest:
                guest.settimeout(None)
                tune(guest)
                try:
                    (session or _session)(model, guest, end, idle, about, say)
                except Exception as problem:   # a bad guest ends the visit, not the stage
                    say(f"the visit ended: {problem!r}")
                finally:
                    model.rewind(0)   # the next guest finds nothing of this text
                    try:
                        guest.shutdown(socket.SHUT_RDWR)   # tells the other side, and wakes our own reader (on Windows closing does that)
                    except OSError:
                        pass


def _doorkeeper(door, allow, guests, say):
    """Accept all the time, also during a visit: strangers in the queue could otherwise keep the owner waiting outside."""
    last = 0
    while True:
        try:
            guest, who = door.accept()
        except OSError as problem:
            if door.fileno() < 0:
                return
            if not isinstance(problem, socket.timeout):   # one bad call must not end the service
                time.sleep(0.1)
            continue
        if who[0] != allow:
            guest.close()
            if time.time() - last > 1:   # somebody who knocks all day must not fill the disk
                say(f"refused {who[0]}")
                last = time.time()
            continue
        try:
            guests.put_nowait(guest)
        except queue.Full:
            guest.close()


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
            if time.time() > end:   # asked before every batch, because a busy guest never leaves the tray empty
                return say("the visit is over: out of time")
            if waiting is None:
                try:
                    waiting, quiet = work.get(timeout=0.5), time.time()
                except queue.Empty:
                    if time.time() - quiet > idle:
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
